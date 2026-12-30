<script lang="ts">
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import ModelsDiscover from '#lib/components/app/models/discover/ModelsDiscover.svelte';
	import { uiStore } from '#lib/stores/index.ts';
	import { untrack } from 'svelte';

	interface Props {
		open?: boolean;
		onOpenChange?: (open: boolean) => void;
	}

	let { onOpenChange, open = $bindable(false) }: Props = $props();

	// the setting can be turned off while the dialog is open: it closes and drops the
	// repo it was asked to show
	$effect(() => {
		if (open && !uiStore.isDiscoverEnabled) {
			untrack(() => {
				uiStore.discoverModelFocus = null;
				handleOpenChange(false);
			});
		}
	});

	function handleOpenChange(value: boolean) {
		open = value;
		onOpenChange?.(value);
	}
</script>

<Dialog.Root onOpenChange={handleOpenChange} {open}>
	<Dialog.Content
		class="md:h-[calc(100vh-4rem)]! md:max-h-240! md:w-[calc(100vw-4rem)]! md:max-w-380!"
		onOpenAutoFocus={(event) => event.preventDefault()}
		variant="panel"
	>
		<Dialog.Header variant="bar">
			<Dialog.Title>Discover</Dialog.Title>

			<Dialog.Description class="sr-only">
				Find models on Hugging Face and download them to the server.
			</Dialog.Description>
		</Dialog.Header>

		<Dialog.Body class="grid overflow-hidden py-0" style="grid-template-columns: auto 1fr;">
			<ModelsDiscover />
		</Dialog.Body>
	</Dialog.Content>
</Dialog.Root>
