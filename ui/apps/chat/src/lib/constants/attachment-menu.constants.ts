import { FILE_TYPE_ICONS } from '#lib/constants/index.ts';
import {
	AttachmentAction,
	AttachmentItemEnabledWhen,
	AttachmentMenuItemId
} from '#lib/enums/index.ts';
import type { AttachmentMenuItem } from '#lib/types/index.ts';

/**
 * File attachment menu items shown in both the desktop dropdown and mobile sheet.
 * The "Tools" submenu is handled separately by each component.
 */
export const ATTACHMENT_FILE_ITEMS: AttachmentMenuItem[] = [
	{
		action: AttachmentAction.FILE_UPLOAD,
		class: 'images-button',
		disabledTooltip: 'Image processing requires a vision model',
		enabledWhen: AttachmentItemEnabledWhen.HAS_VISION_MODALITY,
		icon: FILE_TYPE_ICONS.image,
		id: AttachmentMenuItemId.IMAGES,
		label: 'Images'
	},
	{
		action: AttachmentAction.FILE_UPLOAD,
		class: 'audio-button',
		disabledTooltip: 'Audio files processing requires an audio model',
		enabledWhen: AttachmentItemEnabledWhen.HAS_AUDIO_MODALITY,
		icon: FILE_TYPE_ICONS.audio,
		id: AttachmentMenuItemId.AUDIO,
		label: 'Audio Files'
	},
	{
		action: AttachmentAction.FILE_UPLOAD,
		class: 'video-button',
		disabledTooltip: 'Video files processing requires a video model',
		enabledWhen: AttachmentItemEnabledWhen.HAS_VIDEO_MODALITY,
		icon: FILE_TYPE_ICONS.video,
		id: AttachmentMenuItemId.VIDEO,
		label: 'Video Files'
	},
	{
		action: AttachmentAction.FILE_UPLOAD,
		enabledWhen: AttachmentItemEnabledWhen.ALWAYS,
		icon: FILE_TYPE_ICONS.text,
		id: AttachmentMenuItemId.TEXT,
		label: 'Text Files'
	},
	{
		action: AttachmentAction.FILE_UPLOAD,
		disabledTooltip: 'PDFs will be converted to text. Image-based PDFs may not work properly.',
		enabledWhen: AttachmentItemEnabledWhen.ALWAYS,
		hasEnabledTooltip: true,
		icon: FILE_TYPE_ICONS.pdf,
		id: AttachmentMenuItemId.PDF,
		label: 'PDF Files'
	}
];

/**
 * What the add button offers: tools only with the agent features on, and MCP servers only
 * while Enable MCP is on too.
 */
export function attachmentTooltipText(tools: boolean, mcp = tools): string {
	if (!tools) return 'Add files or prompts';

	return mcp ? 'Add files, prompts, tools or MCP servers' : 'Add files, prompts or tools';
}

/** Text shared by the add menu's two surfaces: the desktop dropdown and the mobile drawer. */
export const ATTACHMENT_MENU_TEXT = {
	ADD_FILES: 'Add files',
	ADD_MCP_SERVERS: 'Add MCP Servers',
	ADD_TO_CHAT: 'Add to chat',
	ALL_TOOLS: 'All tools',
	BACK: 'Back',
	CAMERA: 'Camera',
	CLOSE: 'Close',
	DESCRIPTION: 'Add files, system prompt or pick the tools the model may call',
	DISABLE_GROUP: (group: string) => `Disable ${group}`,
	ENABLE_GROUP: (group: string) => `Enable ${group}`,
	ENABLE_SERVER_FAILED: (server: string, error: unknown) =>
		`Could not turn on ${server}: ${error instanceof Error ? error.message : String(error)}`,
	LOADING_TOOLS: 'Loading tools...',
	MANAGE_MCP_SERVERS: 'Manage MCP Servers',
	MANAGE_TOOLS: 'Manage tools',
	MCP_SERVERS: 'MCP Servers',
	NO_TOOLS: 'No tools available',
	NONE: 'None',
	SYSTEM_MESSAGE: 'System Message',
	TOOLS: 'Tools',
	TOOLS_FAILED: 'Failed to load tools',
	WORKING_DIRECTORY: 'Working directory'
} as const;

/** Modality labels behind the file-upload row's enabled-when flags, both surfaces. */
export const ATTACHMENT_MODALITY_TEXT: Record<AttachmentItemEnabledWhen, string> = {
	[AttachmentItemEnabledWhen.ALWAYS]: '',
	[AttachmentItemEnabledWhen.HAS_AUDIO_MODALITY]: 'Audio',
	[AttachmentItemEnabledWhen.HAS_VIDEO_MODALITY]: 'Video',
	[AttachmentItemEnabledWhen.HAS_VISION_MODALITY]: 'Vision'
};
