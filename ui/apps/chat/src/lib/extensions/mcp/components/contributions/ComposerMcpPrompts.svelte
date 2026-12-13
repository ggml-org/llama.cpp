<script lang="ts">
	import { ChatFormPickerMcpPrompts } from '#lib/extensions/mcp/components/index.ts';
	import {
		addLoadingPrompt,
		failLoadingPrompt,
		fillLoadedPrompt
	} from '#lib/extensions/mcp/composer-prompts.ts';
	import type { ComposerPickerProps } from '#lib/extensions/points/composer.ts';

	let { anchor, composer, isOpen, onClose, query }: ComposerPickerProps = $props();

	let pickerRef: ChatFormPickerMcpPrompts | undefined = $state(undefined);

	export function handleKeydown(event: KeyboardEvent): boolean {
		return pickerRef?.handleKeydown(event) ?? false;
	}
</script>

<ChatFormPickerMcpPrompts
	bind:this={pickerRef}
	customAnchor={anchor}
	{isOpen}
	{onClose}
	onPromptLoadComplete={(placeholderId, result) =>
		fillLoadedPrompt(composer, placeholderId, result)}
	onPromptLoadError={(placeholderId, error) => failLoadingPrompt(composer, placeholderId, error)}
	onPromptLoadStart={(placeholderId, promptInfo, args) =>
		addLoadingPrompt(composer, placeholderId, promptInfo, args)}
	searchQuery={query}
/>
