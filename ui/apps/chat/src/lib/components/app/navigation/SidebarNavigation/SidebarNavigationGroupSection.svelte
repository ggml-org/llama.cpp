<script lang="ts">
	import SidebarNavigationDropZone from './SidebarNavigationDropZone.svelte';
	import SidebarNavigationSectionHeading from './SidebarNavigationSectionHeading.svelte';
	import SidebarNavigationShowMore from './SidebarNavigationShowMore.svelte';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { MoreHorizontal, Pencil, Plus, SquarePen, Trash2 } from '@lucide/svelte';
	import {
		ActionIcon,
		ContextMenuActions,
		DialogConfirmation,
		DropdownMenuActions
	} from '#lib/components/app/index.ts';
	import {
		SIDEBAR_FLUSH_ROWS_CLASS,
		SIDEBAR_ROW_HOVER_CLASS,
		SIDEBAR_SECTION_IDS,
		SIDEBAR_SECTION_LIST_CLASS,
		SIDEBAR_SECTION_PREVIEW_COUNT,
		SIDEBAR_SHOW_MORE_ROW_CLASS
	} from '#lib/constants/index.ts';
	import {
		conversationsStore,
		deviceStore,
		groupsStore,
		sidebarDragStore,
		uiStore
	} from '#lib/stores/index.ts';
	import type { DatabaseConversation, Group, MenuAction } from '#lib/types/index.ts';
	import type { ConversationTreeItem } from '#lib/utils/index.ts';
	import type { Snippet } from 'svelte';
	import { fade } from 'svelte/transition';

	interface Props {
		class?: string;
		group: Group;
		/** The group's chats, forks nested under their parents. */
		items: ConversationTreeItem[];
		/** Row renderer from the list, which owns the per-chat actions. */
		conversationRow: Snippet<[DatabaseConversation, number]>;
	}

	let { class: className = '', conversationRow, group, items }: Props = $props();

	let contextMenuOpen = $state(false);
	let dropdownOpen = $state(false);
	let confirmDeleteOpen = $state(false);

	let sectionId = $derived(`${SIDEBAR_SECTION_IDS.GROUP_PREFIX}${group.id}`);
	let open = $derived(uiStore.isSidebarSectionOpen(sectionId));
	let expanded = $derived(uiStore.isSidebarSectionExpanded(sectionId));
	let shownItems = $derived.by(() => {
		// a dragged chat leaves its section until it is dropped somewhere
		const shown = items.filter(({ conversation }) => conversation.id !== sidebarDragStore.convId);

		return expanded ? shown : shown.slice(0, SIDEBAR_SECTION_PREVIEW_COUNT);
	});

	async function startChat() {
		await conversationsStore.openNewChat({ inNewTab: true });
		await conversationsStore.assignActiveConversationGroup(group.id);
	}

	async function handleDelete() {
		confirmDeleteOpen = false;
		await groupsStore.remove(group.id);
	}

	/** A chat dropped on the section joins the group, and leaves Pinned. */
	async function handleDrop(convId: string) {
		await conversationsStore.setConversationGroup(convId, group.id);
	}

	// the heading's "more actions" dropdown and its right-click menu offer the same actions
	const actions: MenuAction[] = [
		{ icon: SquarePen, label: 'New chat', onclick: () => void startChat() },
		{
			icon: Pencil,
			label: 'Rename',
			onclick: () => uiStore.openGroupDialog({ groupId: group.id }),
			separator: true
		},
		{
			icon: Trash2,
			label: 'Delete',
			onclick: () => (confirmDeleteOpen = true),
			separator: true,
			variant: 'destructive'
		}
	];
</script>

<!-- a group is a section like Pinned and Recent: its chats show here only,
     and a chat dropped anywhere on it joins the group -->
<SidebarNavigationDropZone
	class="flex min-w-0 flex-col"
	highlighted={contextMenuOpen || dropdownOpen}
	holds={(convId) => items.some(({ conversation }) => conversation.id === convId)}
	onDrop={handleDrop}
	{sectionId}
>
	{#snippet heading()}
		<ContextMenuActions bind:open={contextMenuOpen} {actions}>
			<SidebarNavigationSectionHeading
				class={className}
				dragId={sectionId}
				highlighted={contextMenuOpen || dropdownOpen}
				label={group.name}
				onToggle={() => uiStore.toggleSidebarSection(sectionId)}
				{open}
			>
				{#snippet trailing()}
					<!-- shown on hover, and always on a phone, which has none -->
					<div
						class="flex items-center gap-0.5 opacity-0 transition-opacity group-focus-within/heading:opacity-100 group-hover/heading:opacity-100 {dropdownOpen ||
						deviceStore.isMobile
							? 'opacity-100'
							: ''}"
					>
						<ActionIcon
							ariaLabel="New chat in {group.name}"
							class="h-6 w-6"
							icon={Plus}
							iconSize="h-3 w-3"
							onclick={() => void startChat()}
							tooltip="New chat in group"
						/>

						<DropdownMenuActions
							bind:open={dropdownOpen}
							{actions}
							triggerIcon={MoreHorizontal}
							triggerTooltip="Group actions"
						/>
					</div>
				{/snippet}
			</SidebarNavigationSectionHeading>
		</ContextMenuActions>
	{/snippet}

	<Collapsible.Root {open}
		><Collapsible.Content>
			<ul
				class="flex w-full min-w-0 flex-col {SIDEBAR_SECTION_LIST_CLASS} {SIDEBAR_FLUSH_ROWS_CLASS} {className}"
			>
				{#each shownItems as { conversation, depth } (conversation.id)}
					<li
						transition:fade={uiStore.sidebarRowTransition(sectionId)}
						class="group/item relative p-0"
					>
						{@render conversationRow(conversation, depth)}
					</li>
				{:else}
					<li>
						<button
							class="w-full rounded-lg px-2 py-1.5 md:px-(--sidebar-row-padding) md:py-1.75 text-left text-caption text-muted-foreground transition-colors hover:text-foreground {SIDEBAR_ROW_HOVER_CLASS}"
							onclick={() => void startChat()}
							type="button"
						>
							Start a chat in this group
						</button>
					</li>
				{/each}

				{#if items.length > SIDEBAR_SECTION_PREVIEW_COUNT}
					<!-- only an opened section is long enough for its row to need to stick -->
					<li class={expanded ? SIDEBAR_SHOW_MORE_ROW_CLASS : 'p-0'}>
						<SidebarNavigationShowMore
							{expanded}
							onToggle={() => uiStore.toggleSidebarSectionExpanded(sectionId)}
						/>
					</li>
				{/if}
			</ul>
		</Collapsible.Content></Collapsible.Root
	>
</SidebarNavigationDropZone>

<DialogConfirmation
	confirmText="Delete"
	description="Its chats stay in your history, outside any group."
	onCancel={() => (confirmDeleteOpen = false)}
	onConfirm={handleDelete}
	open={confirmDeleteOpen}
	title="Delete {group.name}?"
	variant="destructive"
/>
