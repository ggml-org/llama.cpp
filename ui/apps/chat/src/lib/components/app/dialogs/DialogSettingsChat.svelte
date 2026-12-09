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

	const TITLE = 'Settings';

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
			? 'md:max-w-236!'
			: 'md:max-w-176!'} flex flex-col overflow-hidden p-0 gap-0"
		onOpenAutoFocus={(event) => {
			// a phone keeps its keyboard down; a setting picked in the search takes the focus itself
			if (deviceStore.isMobile || initialKey) event.preventDefault();
		}}
	>
		<!-- the title and the close stay put, the body scrolls on its own below them -->
		<Dialog.Header class="shrink-0 border-b border-border/50 p-4 md:py-3" showCloseButton={false}>
			<Dialog.Title class="text-label leading-5 font-medium">{TITLE}</Dialog.Title>

			<!-- the header is flush with the dialog, so the corner close needs its own inset -->
			<Dialog.Close
				class="absolute top-3.5 right-4 rounded-xs opacity-70 ring-offset-background transition-opacity hover:opacity-100 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus:outline-hidden max-md:top-1 max-md:right-1 {PANEL_CLOSE_MOBILE_CLASS}"
			>
				<X class="size-4" />

				<span class="sr-only">Close</span>
			</Dialog.Close>
		</Dialog.Header>

		<div class="min-h-0 flex-1 overflow-y-auto md:px-4">
			<SettingsChat
				{initialKey}
				{initialSection}
				onMenuVisibilityChange={(shown) => (showMenu = shown)}
				onSectionChange={() => {}}
			/>
		</div>
	</Dialog.Content>
</Dialog.Root>
