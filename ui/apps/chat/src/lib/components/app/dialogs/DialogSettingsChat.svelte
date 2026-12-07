<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { X } from '@lucide/svelte';
	import { SettingsChat } from '#lib/components/app/settings/index.ts';
	import { PANEL_CLOSE_MOBILE_CLASS } from '#lib/constants/index.ts';
	import { deviceStore } from '#lib/stores/index.ts';

	interface Props {
		open?: boolean;
		onOpenChange?: (open: boolean) => void;
		initialSection?: string;
		/** The setting to bring into view in that section. */
		initialKey?: string;
	}

	let { initialKey, initialSection, onOpenChange, open = $bindable(false) }: Props = $props();

	function handleOpenChange(value: boolean) {
		open = value;
		onOpenChange?.(value);
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content
		class="md:h-[calc(100vh-4rem)]! md:max-h-240! md:w-[calc(100vw-4rem)]! md:max-w-6xl! flex flex-col p-0 md:p-6 gap-0"
		onOpenAutoFocus={(event) => {
			// a phone keeps its keyboard down; a setting picked in the search takes the focus itself
			if (deviceStore.isMobile || initialKey) event.preventDefault();
		}}
	>
		<Dialog.Header class="md:p-0 p-4" showCloseButton={false}>
			<Dialog.Title>Settings</Dialog.Title>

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
			onSectionChange={() => {}}
		/>
	</Dialog.Content>
</Dialog.Root>
