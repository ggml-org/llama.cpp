<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { X } from '@lucide/svelte';
	import { SettingsChat } from '#lib/components/app/settings/index.ts';
	import { PANEL_CLOSE_MOBILE_CLASS, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { deviceStore, settingsStore } from '#lib/stores/index.ts';

	interface Props {
		open?: boolean;
		onOpenChange?: (open: boolean) => void;
		initialSection?: string;
		/** The setting to bring into view in that section. */
		initialKey?: string;
	}

	let { initialKey, initialSection, onOpenChange, open = $bindable(false) }: Props = $props();

	// the menu rides the advanced switch, and the dialog widens for it
	let showMenu = $state(settingsStore.config[SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS] === true);

	function handleOpenChange(value: boolean) {
		open = value;
		onOpenChange?.(value);
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<!-- the width travels between the two measures rather than jumping, so the menu's space
		     and the fade have something to happen against -->
	<Dialog.Content
		class="md:h-[calc(100vh-4rem)]! md:max-h-240! md:w-[calc(100vw-4rem)]! transition-[max-width] duration-300 ease-out {showMenu
			? 'md:max-w-6xl!'
			: 'md:max-w-180!'} flex flex-col p-0 md:p-6 gap-0"
		onOpenAutoFocus={(event) => {
			// a phone keeps its keyboard down; a setting picked in the search takes the focus itself
			if (deviceStore.isMobile || initialKey) event.preventDefault();
		}}
	>
		<!-- the header keeps the close at the top right, pinned as always; with General alone the
		     title is not here but at the top of the scrolling content, so it travels with it -->
		<Dialog.Header class="md:p-0 p-4" showCloseButton={false}>
			{#if showMenu}
				<Dialog.Title>Settings</Dialog.Title>
			{/if}

			<!-- the body is flush with the dialog, so the corner close needs its own inset -->
			<Dialog.Close
				class="absolute top-0 right-0 rounded-xs opacity-70 ring-offset-background transition-opacity hover:opacity-100 focus:ring-2 focus:ring-ring focus:ring-offset-2 focus:outline-hidden max-md:top-1 max-md:right-1 {PANEL_CLOSE_MOBILE_CLASS}"
			>
				<X class="size-4" />

				<span class="sr-only">Close</span>
			</Dialog.Close>
		</Dialog.Header>

		<SettingsChat
			{initialKey}
			{initialSection}
			onClose={() => (open = false)}
			onMenuVisibilityChange={(shown) => (showMenu = shown)}
			onSectionChange={() => {}}
		>
			{#snippet title()}
				<Dialog.Title>Settings</Dialog.Title>
			{/snippet}
		</SettingsChat>
	</Dialog.Content>
</Dialog.Root>
