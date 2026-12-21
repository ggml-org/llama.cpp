<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { SettingsChat } from '#lib/components/app/settings/index.ts';
	import {
		SETTINGS_DIALOG_MAX_HEIGHT,
		SETTINGS_DIALOG_MAX_WIDTH,
		SETTINGS_KEYS
	} from '#lib/constants/index.ts';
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
		     and the fade have something to happen against. With the menu the height holds still
		     between sections; General alone is as tall as its settings -->
	<Dialog.Content
		class="{SETTINGS_DIALOG_MAX_HEIGHT} md:w-[calc(100vw-4rem)]! transition-[max-width] duration-300 ease-out backdrop-filter-none! {showMenu
			? `md:h-[calc(100vh-4rem)]! ${SETTINGS_DIALOG_MAX_WIDTH.WITH_MENU}`
			: SETTINGS_DIALOG_MAX_WIDTH.WITHOUT_MENU}"
		onOpenAutoFocus={(event) => {
			// a phone keeps its keyboard down; a setting picked in the search takes the focus itself
			if (deviceStore.isMobile || initialKey) event.preventDefault();
		}}
		variant="panel"
	>
		<!-- the dialog's own frosting, on a layer beside the content and not on the dialog: WebKit
		     draws no backdrop blur inside an element that has one, and the back button of an MCP
		     server's details needs its own over what scrolls under it -->
		<div
			aria-hidden="true"
			class="pointer-events-none absolute inset-0 -z-10 rounded-[inherit] backdrop-blur-(--blur-surface) backdrop-saturate-150"
		></div>

		<!-- the title and the close stay put, the body scrolls on its own below them -->
		<Dialog.Header variant="bar">
			<Dialog.Title>{TITLE}</Dialog.Title>
		</Dialog.Header>

		<Dialog.Body class="p-0 md:px-4">
			<SettingsChat
				{initialKey}
				{initialSection}
				onMenuVisibilityChange={(shown) => (showMenu = shown)}
				onSectionChange={() => {}}
			/>
		</Dialog.Body>
	</Dialog.Content>
</Dialog.Root>
