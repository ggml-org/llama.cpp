<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { McpLogo } from '#lib/components/app/misc/index.ts';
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
	<Dialog.Content
		class="md:h-[calc(100vh-4rem)]! md:max-h-240! md:w-[calc(100vw-4rem)]! md:max-w-360! flex flex-col p-4"
		onOpenAutoFocus={(event) => deviceStore.isMobile && event.preventDefault()}
	>
		<Dialog.Header>
			<Dialog.Title class="flex items-center gap-2">
				<McpLogo class="size-5" />

				<span>MCP Servers</span>
			</Dialog.Title>
		</Dialog.Header>

		<!-- the pages extensions contribute, the MCP servers among them -->
		<div class="mt-4 min-h-0 flex-1">
			<SettingsChatMcpServersTab />
		</div>
	</Dialog.Content>
</Dialog.Root>
