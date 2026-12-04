import {
	BuiltInTool,
	EditSystemPromptAction,
	EditSystemPromptScope,
	JsonSchemaType,
	ToolCallType,
	ToolSource
} from '#lib/enums/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

export const EDIT_SYSTEM_PROMPT_TOOL_NAME = BuiltInTool.BROWSER_EDIT_SYSTEM_PROMPT;

/** Key of the tool in the disabled tools lists, same format as toolsStore.toolKey */
export const EDIT_SYSTEM_PROMPT_TOOL_KEY = `${ToolSource.BROWSER}:${EDIT_SYSTEM_PROMPT_TOOL_NAME}`;

/** Cap on the prompt text the tool writes, so a runaway loop stays bounded */
export const EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS = 32_000;

/** Separator `append` puts between the current prompt and the new text */
export const EDIT_SYSTEM_PROMPT_APPEND_SEPARATOR = '\n\n';

const DESCRIPTION = `Read or change a system prompt. The scope picks which one:
- "conversation" (default): the system prompt of the current chat - the instructions at the head of the conversation, which the user can also see and edit in the chat form. Changes apply to the requests that follow in this chat.
- "global": the default system prompt from the settings, which new conversations are started with. Changes apply to the conversations created from now on; existing chats keep their own prompt.
Actions:
- show: the current prompt, or a notice that none is set.
- set: replace the whole prompt with content.
- append: add content after the current prompt, creating one when there is none.
- remove: delete the prompt.
The conversation's own history is untouched either way.
Example, the user says "from now on answer in German": action="append", content="Answer in German from now on."; the user asks for that in every chat from now on: the same call with scope="global".`;

export function buildEditSystemPromptToolDefinition(): OpenAIToolDefinition {
	return {
		function: {
			description: DESCRIPTION,
			name: EDIT_SYSTEM_PROMPT_TOOL_NAME,
			parameters: {
				properties: {
					action: {
						description:
							'What to do: show the current prompt, set a new one, append to it, or remove it',
						enum: Object.values(EditSystemPromptAction),
						type: JsonSchemaType.STRING
					},
					content: {
						description: `The prompt text for "set" or "append", max ${EDIT_SYSTEM_PROMPT_CONTENT_MAX_CHARS} characters; ignored otherwise`,
						type: JsonSchemaType.STRING
					},
					scope: {
						default: EditSystemPromptScope.CONVERSATION,
						description:
							'Which prompt to edit: "conversation" (default) for the current chat, "global" for the default new conversations start with',
						enum: Object.values(EditSystemPromptScope),
						type: JsonSchemaType.STRING
					}
				},
				required: ['action'],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	};
}
