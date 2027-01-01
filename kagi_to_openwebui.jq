# Convert a Kagi Assistant conversation export ("Greeting Response" schema) into
# the array of chat rows that Open WebUI's "Import Chats" dialog accepts.
#
#   jq -f kagi_to_openwebui.jq 'Greeting Response.json' > openwebui.json
#   jq -f kagi_to_openwebui.jq < messages.json
#
# The dialog posts rows to /api/v1/chats/import, which reads chat.title,
# chat.history.messages and history.currentId, assigns its own chat id and takes
# each message's author from the importing user, so nothing here relies on
# server-side ids. Messages are emitted as a linear chain: Kagi has no branches.

# Flatten Kagi content (a string, or text parts) into plain text.
def text_of:
  if type == "string" then .
  elif type == "object" then (.text // "")
  elif type == "array" then
    map(if type == "string" then . elif type == "object" then (.text // "") else "" end)
    | join("")
  else "" end;

# Seconds since the epoch from an ISO timestamp or an epoch number.
def epoch_of:
  if type == "number" then
    if . > 100000000000 then (. / 1000 | floor) else floor end
  elif type == "string" then
    (try (.[0:19] + "Z" | fromdateiso8601) catch null)
  else null end;

# Kagi references (url/title/snippet) -> Open WebUI `sources` entries.
def sources_of:
  [ (if type == "array" then . else [] end)
    | .[]
    | (if type == "string" then {url: .} else . end)
    | {url: (.url // .link // .href), title: (.title // .name), snippet: (.snippet // .text)}
    | select((.url | type) == "string" and (.url | length) > 0)
  ]
  | to_entries
  | map(
      .key as $i
      | .value as $ref
      | {
          source: {name: ($ref.title // $ref.url), id: $ref.url},
          metadata: [{source: $ref.url, name: ($ref.title // $ref.url), url: $ref.url}],
          citation_ids: [$i + 1]
        }
        + (if $ref.snippet then {document: [$ref.snippet]} else {} end)
    );

# One Kagi message -> one Open WebUI history message. Ids are positional, so
# they stay stable for a given export; parentId/childrenIds are linked later.
def message_of($index; $base_ts; $fallback_model):
  . as $raw
  | (($raw.created_at | epoch_of) // $base_ts) as $ts
  | ($raw.content | text_of) as $text
  | ($raw.role // "user") as $role
  | (($raw.model_name // $raw.model // $fallback_model)
     | if type == "string" then . else null end) as $model
  | ($raw.reasoning // $raw.reasoning_content // $raw.thinking // null) as $reasoning
  | ({
      id: "kagi-\($index + 1)",
      role: $role,
      content: $text,
      timestamp: $ts,
      parentId: (if $index == 0 then null else "kagi-\($index)" end),
      childrenIds: []
    }
    + (if $role == "assistant" then
        {
          model: $model,
          modelIdx: 0,
          done: true,
          output: ([
            (if ($reasoning | type) == "string" and ($reasoning | length) > 0 then
               {
                 id: "rs_kagi_\($index + 1)",
                 type: "reasoning",
                 status: "completed",
                 content: [{type: "reasoning_text", text: $reasoning}],
                 summary: []
               }
             else empty end),
            {
              id: "msg_kagi_\($index + 1)",
              type: "message",
              role: "assistant",
              status: "completed",
              content: [{type: "output_text", text: $text, annotations: [], logprobs: []}]
            }
          ])
        }
      else {files: []} end)
    # User turns carry the selected model in `models`, replies in `model`.
    + (if $role != "assistant" and ($model | type) == "string"
       then {models: [$model]} else {} end)
    + (if $role == "assistant"
          and (($raw.tokens | type) == "number" or ($raw.cost_usd | type) == "number") then
        {
          usage: ({is_byok: false}
                  + (if ($raw.tokens | type) == "number" then {total_tokens: $raw.tokens} else {} end)
                  + (if ($raw.cost_usd | type) == "number" then {cost: $raw.cost_usd} else {} end))
        }
      else {} end)
    + (if $role == "assistant" and ($raw.duration_ms | type) == "number" then
        {meta: {
          response_started_at: $ts,
          response_ended_at: ($ts + ($raw.duration_ms / 1000))
        }}
      else {} end)
    + (if $role == "assistant" then
        (($raw.references | sources_of) as $sources
         | if ($sources | length) > 0 then {sources: $sources} else {} end)
      else {} end));

def chat_of:
  . as $export
  | ($export.conversation // {}) as $conv
  | ($export.messages // []) as $raw
  | if ($raw | length) == 0 then error("conversation has no messages") else . end
  | (($conv.created_at | epoch_of) // ($raw[0].created_at | epoch_of)) as $base_ts
  # Missing timestamps inherit the previous message's time, so the chain stays ordered.
  | (reduce ($raw | to_entries[]) as $e
       ({messages: [], last: ($base_ts // (now | floor))};
        (($e.value.created_at | epoch_of) // .last) as $ts
        | .messages += [($e.value | message_of($e.key; $ts; $conv.model_name))]
        | .last = $ts)
     | .messages) as $built
  | ($built | length) as $count
  | ($built
     | to_entries
     | map(.value + {
         childrenIds: (if .key == ($count - 1) then [] else ["kagi-\(.key + 2)"] end)
       })) as $messages
  | ($messages
     | map(select(.role == "assistant" and (.model | type) == "string") | .model)
     | unique) as $models
  | ($conv.title // "Kagi Chat") as $title
  | ($messages[0].timestamp // $base_ts // (now | floor)) as $start
  | ($messages | map(.timestamp) | max // $start) as $end
  | {
      # The server assigns the real ids; this one just has to differ per chat.
      id: "kagi-\($start)",
      user_id: "",
      title: $title,
      chat: {
        id: "kagi-\($start)",
        title: $title,
        models: (if ($models | length) > 0 then $models
                 elif ($conv.model_name | type) == "string" then [$conv.model_name]
                 else [] end),
        working_directory: "",
        files: [],
        tags: [],
        timestamp: ($start * 1000),
        history: {
          messages: ($messages | map({key: .id, value: .}) | from_entries),
          currentId: ($messages | last | .id)
        }
      },
      created_at: $start,
      updated_at: $end,
      meta: {},
      variables: {},
      pinned: false,
      archived: false,
      folder_id: null
    };

if type == "array" then map(chat_of) else [chat_of] end
