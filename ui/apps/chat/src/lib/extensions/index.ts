export type {
	ComposerAttachments,
	ComposerAttachmentsProps,
	ComposerCommand,
	ComposerHandle,
	ComposerPicker,
	ComposerPickerExports,
	ComposerPickerProps
} from '#lib/extensions/points/composer.ts';
export { findAttachmentRenderer, findMessageRenderer } from './points/renderers';
export type {
	AttachmentRenderer,
	AttachmentRendererProps,
	MessageRenderer,
	MessageRendererProps
} from '#lib/extensions/points/renderers.ts';
export type { SettingsAction } from './points/settings';
export type {
	FlowHook,
	FlowInfo,
	ToolGroupIdentityProps,
	ToolProvider,
	ToolProviderCall,
	ToolProviderContext,
	ToolProviderEmptyHint,
	ToolProviderEntry
} from '#lib/extensions/points/tools.ts';
export { ExtensionRegistry, extensions } from './registry.svelte';
export type {
	Extension,
	ExtensionContext,
	ExtensionManifest,
	ExtensionPoint,
	ExtensionPoints
} from '#lib/extensions/types.ts';
