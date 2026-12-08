<script lang="ts">
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import SettingsChatToolsTab from '#lib/components/app/settings/SettingsChat/SettingsChatToolsTab.svelte';
	import { ATTACHMENT_MENU_TEXT, CHAT_FORM_PANEL_OFFSET } from '#lib/constants/index.ts';

	interface Props {
		/** The chat form's card: the panel opens under it, as wide as it is. */
		anchor: HTMLElement | null | undefined;
		open: boolean;
	}

	let { anchor, open = $bindable(false) }: Props = $props();
</script>

<!-- the tools a chat may use, their approvals and what a call's line shows: opened from the +
     menu's Tools row, under the chat form and as wide as it (above it where there is no room) -->
<Popover.Root bind:open>
	<Popover.Trigger aria-hidden="true" class="pointer-events-none absolute opacity-0" tabindex={-1}>
		<span class="sr-only">{ATTACHMENT_MENU_TEXT.TOOLS}</span>
	</Popover.Trigger>

	<Popover.Content
		align="start"
		aria-label={ATTACHMENT_MENU_TEXT.TOOLS}
		class="max-h-(--bits-popover-content-available-height) w-(--bits-popover-anchor-width) overflow-y-auto rounded-xl p-3"
		customAnchor={anchor}
		side="bottom"
		sideOffset={CHAT_FORM_PANEL_OFFSET}
	>
		<SettingsChatToolsTab />
	</Popover.Content>
</Popover.Root>
