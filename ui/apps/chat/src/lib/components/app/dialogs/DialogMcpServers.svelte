<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { SettingsChatMcpServersTab } from '#lib/components/app/settings/index.ts';
	import { deviceStore } from '#lib/stores/index.ts';

	interface Props {
		open?: boolean;
		onOpenChange?: (open: boolean) => void;
	}

	let { onOpenChange, open = $bindable(false) }: Props = $props();

	function handleOpenChange(value: boolean) {
		open = value;
		onOpenChange?.(value);
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<!-- as wide as the settings with their menu, two server cards to a row -->
	<Dialog.Content
		class="md:h-[calc(100vh-4rem)]! md:max-h-240! md:w-[calc(100vw-4rem)]! md:max-w-236!"
		onOpenAutoFocus={(event) => deviceStore.isMobile && event.preventDefault()}
		variant="panel"
	>
		<Dialog.Header variant="bar">
			<Dialog.Title>MCP Servers</Dialog.Title>
		</Dialog.Header>

		<!-- the pages extensions contribute, the MCP servers among them -->
		<Dialog.Body>
			<SettingsChatMcpServersTab />
		</Dialog.Body>
	</Dialog.Content>
</Dialog.Root>
