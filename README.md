This is a human-written README for a vibecoded script for converting Kagi Assistant JSON chat exports into a format that can be imported by OpenRouter.

Tested working 12-26-26 but I would expect breakage after some time since neither format should be assumed to be stable. The agent, using Deepseek V4.1 Flash, only needed an export from both chat platforms to do the conversion plus a couple extra tries to get it right.

**After importing a conversation, remove the imported models.** You can add them right back. The reason for this is because the imported models can't seem to access tools.
