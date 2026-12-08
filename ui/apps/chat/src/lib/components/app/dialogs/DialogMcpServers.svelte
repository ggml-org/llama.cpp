<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { SettingsChatMcpServersTab } from '#lib/components/app/settings/index.ts';
	import { SETTINGS_DIALOG_MAX_WIDTH } from '#lib/constants/index.ts';
	import { deviceStore } from '#lib/stores/index.ts';

	interface Props {
		open?: boolean;
		onOpenChange?: (open: boolean) => void;
	}

	let { onOpenChange, open = $bindable(false) }: Props = $props();

	const TITLE = 'MCP Servers';

	function handleOpenChange(value: boolean) {
		open = value;
		onOpenChange?.(value);
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<!-- one column of server cards, at the measure of the settings dialog without its menu -->
	<Dialog.Content
		class="md:h-[calc(100vh-4rem)]! md:max-h-240! md:w-[calc(100vw-4rem)]! {SETTINGS_DIALOG_MAX_WIDTH.WITHOUT_MENU} backdrop-filter-none!"
		onOpenAutoFocus={(event) => deviceStore.isMobile && event.preventDefault()}
		variant="panel"
	>
		<!-- the dialog's own frosting, on a layer beside the content and not on the dialog: WebKit
		     draws no backdrop blur inside an element that has one, and the back button of a
		     server's details needs its own over what scrolls under it -->
		<div
			aria-hidden="true"
			class="pointer-events-none absolute inset-0 -z-10 rounded-[inherit] backdrop-blur-(--blur-surface) backdrop-saturate-150"
		></div>

		<Dialog.Header variant="bar">
			<Dialog.Title>{TITLE}</Dialog.Title>
		</Dialog.Header>

		<!-- the pages extensions contribute, the MCP servers among them -->
		<Dialog.Body class="md:p-6">
			<SettingsChatMcpServersTab />
		</Dialog.Body>
	</Dialog.Content>
</Dialog.Root>
