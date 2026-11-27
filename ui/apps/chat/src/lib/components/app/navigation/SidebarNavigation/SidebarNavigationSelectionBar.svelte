<script lang="ts">
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import { Archive, ArchiveRestore, Download, Pin, PinOff, Trash2, X } from '@lucide/svelte';
	import {
		ActionIcon,
		DialogConfirmation,
		DialogConversationArchive
	} from '#lib/components/app/index.ts';
	import { TooltipSide } from '#lib/enums/index.ts';

	interface Props {
		class?: string;
		selectedCount: number;
		visibleCount: number;
		allVisibleSelected: boolean;
		someVisibleSelected: boolean;
		allSelectedArchived: boolean;
		someSelectedPinned: boolean;
		pinStateIsMixed: boolean;
		onSelectAllToggle: () => void;
		onBulkArchiveToggle: () => void;
		onBulkPinToggle: () => void;
		onBulkExport: () => void;
		onBulkDelete: () => void;
		onClose: () => void;
	}

	let {
		allSelectedArchived,
		allVisibleSelected,
		class: className = '',
		onBulkArchiveToggle,
		onBulkDelete,
		onBulkExport,
		onBulkPinToggle,
		onClose,
		onSelectAllToggle,
		pinStateIsMixed,
		selectedCount,
		someSelectedPinned,
		someVisibleSelected,
		visibleCount
	}: Props = $props();

	let showDeleteDialog = $state(false);
	let showArchiveDialog = $state(false);

	function handleDeleteClick() {
		showDeleteDialog = true;
	}

	// filing a selection away takes it out of the sidebar, so it asks first;
	// restoring it does not
	function handleArchiveClick() {
		if (allSelectedArchived) {
			onBulkArchiveToggle();

			return;
		}

		showArchiveDialog = true;
	}

	function handleDeleteConfirm() {
		showDeleteDialog = false;
		onBulkDelete();
	}

	function handleDeleteCancel() {
		showDeleteDialog = false;
	}

	const hasSelection = $derived(selectedCount > 0);
	const isMasterChecked = $derived(allVisibleSelected);
	const isMasterIndeterminate = $derived(!allVisibleSelected && someVisibleSelected);

	const pinTooltip = $derived(
		hasSelection
			? pinStateIsMixed
				? 'Unavailable for mixed state selection'
				: someSelectedPinned
					? selectedCount === 1
						? 'Unpin'
						: 'Unpin all'
					: selectedCount === 1
						? 'Pin'
						: 'Pin all'
			: 'Pin'
	);

	const pinDisabled = $derived(!hasSelection || pinStateIsMixed);

	// a selection entirely filed away offers Restore, any other one offers Archive,
	// so the action is never ambiguous about what it will do to the selection
	const archiveTooltip = $derived(
		!hasSelection
			? 'Archive'
			: allSelectedArchived
				? selectedCount === 1
					? 'Restore'
					: 'Restore all'
				: selectedCount === 1
					? 'Archive'
					: 'Archive all'
	);
</script>

<div
	aria-label="Bulk actions for selected conversations"
	class="flex items-center gap-1.5 rounded-xl bg-background/50 px-2 py-1.5 elevated-surface backdrop-blur-xl {className}"
	role="toolbar"
>
	<label class="flex min-w-0 cursor-pointer items-center gap-2">
		<Checkbox
			aria-label={isMasterChecked ? 'Deselect all' : 'Select all'}
			checked={isMasterChecked}
			indeterminate={isMasterIndeterminate}
			onCheckedChange={onSelectAllToggle}
		/>

		<span class="truncate text-label-sm text-muted-foreground">
			{selectedCount} / {visibleCount} selected
		</span>
	</label>

	<div class="ml-auto flex items-center gap-0.75">
		<ActionIcon
			ariaLabel={pinTooltip}
			class="size-7 rounded-md bg-transparent backdrop-blur-none hover:bg-accent! {pinDisabled
				? 'cursor-not-allowed'
				: ''} {!pinDisabled ? 'opacity-100' : 'opacity-40'}"
			disabled={pinDisabled}
			icon={someSelectedPinned ? PinOff : Pin}
			iconSize="size-icon-sm"
			onclick={onBulkPinToggle}
			size="sm"
			tooltip={pinTooltip}
			tooltipSide={TooltipSide.TOP}
		/>

		<ActionIcon
			ariaLabel={archiveTooltip}
			class="size-7 rounded-md bg-transparent backdrop-blur-none hover:bg-accent! {hasSelection
				? 'opacity-100'
				: 'opacity-40'}"
			disabled={!hasSelection}
			icon={allSelectedArchived ? ArchiveRestore : Archive}
			iconSize="size-icon-sm"
			onclick={handleArchiveClick}
			size="sm"
			tooltip={archiveTooltip}
			tooltipSide={TooltipSide.TOP}
		/>

		<ActionIcon
			ariaLabel="Export selected"
			class="size-7 rounded-md bg-transparent backdrop-blur-none hover:bg-accent! {hasSelection
				? 'opacity-100'
				: 'opacity-40'}"
			disabled={!hasSelection}
			icon={Download}
			iconSize="size-icon-sm"
			onclick={onBulkExport}
			size="sm"
			tooltip={hasSelection ? 'Export' : 'Export'}
			tooltipSide={TooltipSide.TOP}
		/>

		<ActionIcon
			ariaLabel="Delete selected"
			class="size-7 rounded-md bg-transparent backdrop-blur-none hover:bg-destructive/10! dark:hover:bg-destructive/20! disabled:hover:bg-transparent {hasSelection
				? 'opacity-100'
				: 'opacity-40'}"
			disabled={!hasSelection}
			icon={Trash2}
			iconSize="size-icon-sm text-destructive"
			onclick={handleDeleteClick}
			size="sm"
			tooltip="Delete selected"
			tooltipSide={TooltipSide.TOP}
		/>

		<div aria-hidden="true" class="mx-1 h-4 w-px bg-border"></div>

		<ActionIcon
			ariaLabel="Exit bulk selection mode"
			class="size-7 rounded-md bg-transparent backdrop-blur-none hover:bg-accent!"
			icon={X}
			iconSize="size-icon-sm"
			onclick={onClose}
			size="sm"
			tooltip="Exit bulk selection mode"
			tooltipSide={TooltipSide.TOP}
		/>
	</div>
</div>

<DialogConversationArchive
	bind:open={showArchiveDialog}
	onCancel={() => (showArchiveDialog = false)}
	onConfirm={() => {
		showArchiveDialog = false;
		onBulkArchiveToggle();
	}}
/>

<DialogConfirmation
	bind:open={showDeleteDialog}
	cancelText="Cancel"
	confirmText={selectedCount === 1 ? 'Delete' : `Delete ${selectedCount}`}
	description="This action cannot be undone. The selected conversation{selectedCount === 1
		? ''
		: 's'} and {selectedCount === 1
		? 'its'
		: 'their'} messages will be permanently removed, including any forks."
	icon={Trash2}
	onCancel={handleDeleteCancel}
	onConfirm={handleDeleteConfirm}
	title="Delete {selectedCount} conversation{selectedCount === 1 ? '' : 's'}"
	variant="destructive"
/>
