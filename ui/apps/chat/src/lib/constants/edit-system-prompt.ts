import {
	BuiltInTool,
	EditSystemPromptAction,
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

const DESCRIPTION = `Read or change the system prompt of the current chat - the instructions at the head of the conversation, which the user can also see and edit in the chat form.
- show: the current system prompt, or a notice that none is set.
- set: replace the whole prompt with content.
- append: add content after the current prompt, creating one when there is none.
- remove: delete the system prompt.
Changes are saved to the chat and apply to the requests that follow; the conversation's own history is untouched.
Example, the user says "from now on answer in German": action="append", content="Answer in German from now on."`;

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
					}
				},
				required: ['action'],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	};
}
