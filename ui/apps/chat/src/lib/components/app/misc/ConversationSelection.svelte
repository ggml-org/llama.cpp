<script lang="ts">
	import { SearchInput } from '@ggml-org/llama-ui/app/forms';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import { ScrollArea } from '@ggml-org/llama-ui/ui/scroll-area';
	import { UI_DATA_ATTRS } from '#lib/constants/index.ts';
	import {
		conversationLabel,
		useConversationSearch
	} from '#lib/hooks/use-conversation-search.svelte.ts';
	import { useMarqueeSelection } from '#lib/hooks/use-marquee-selection.svelte.ts';
	import { SvelteSet } from 'svelte/reactivity';

	interface Props {
		conversations: DatabaseConversation[];
		messageCountMap?: Map<string, number>;
		mode: 'export' | 'import';
		onCancel: () => void;
		onConfirm: (selectedConversations: DatabaseConversation[]) => void;
		isOpen?: boolean;
	}

	let {
		conversations,
		isOpen = true,
		messageCountMap = new Map(),
		mode,
		onCancel,
		onConfirm
	}: Props = $props();

	const search = useConversationSearch(() => conversations);
	let selectedIds = $state.raw<SvelteSet<string>>(getInitialSelectedIds());

	function getInitialSelectedIds(): SvelteSet<string> {
		return new SvelteSet(conversations.map((c) => c.id));
	}

	let filteredConversations = $derived(search.filtered);

	let orderedIds = $derived(filteredConversations.map((c) => c.id));

	let allSelected = $derived(
		filteredConversations.length > 0 &&
			filteredConversations.every((conv) => selectedIds.has(conv.id))
	);

	let someSelected = $derived(
		filteredConversations.some((conv) => selectedIds.has(conv.id)) && !allSelected
	);

	const marquee = useMarqueeSelection({
		enabled: () => isOpen,
		orderedIds: () => orderedIds,
		selectedIds: () => selectedIds
	});

	function toggleAll() {
		const newSet = new SvelteSet(selectedIds);

		if (allSelected) {
			filteredConversations.forEach((conv) => newSet.delete(conv.id));
		} else {
			filteredConversations.forEach((conv) => newSet.add(conv.id));
		}

		selectedIds = newSet;
	}

	function handleConfirm() {
		const selected = conversations.filter((conv) => selectedIds.has(conv.id));

		onConfirm(selected);
	}

	function handleCancel() {
		selectedIds = getInitialSelectedIds();
		search.query = '';
		marquee.reset();

		onCancel();
	}

	export function reset() {
		selectedIds = getInitialSelectedIds();
		search.query = '';
		marquee.reset();
	}
</script>

<div class="space-y-4">
	<SearchInput bind:value={search.query} placeholder="Search conversations..." />

	<div class="flex items-center justify-between text-body-sm text-muted-foreground">
		<span>
			{selectedIds.size} of {conversations.length} selected
			{#if search.query}
				({filteredConversations.length} shown)
			{/if}
		</span>
	</div>

	<div class="overflow-hidden rounded-md border">
		<ScrollArea class="h-100">
			<table class="w-full">
				<thead class="sticky top-0 z-10 bg-muted">
					<tr class="border-b border-divider">
						<th class="w-12 p-3 text-left">
							<Checkbox
								checked={allSelected}
								indeterminate={someSelected}
								onCheckedChange={toggleAll}
							/>
						</th>

						<th class="p-3 text-left text-label">Conversation Name</th>

						<th class="w-32 p-3 text-left text-label">Messages</th>
					</tr>
				</thead>

				<tbody>
					{#if filteredConversations.length === 0}
						<tr>
							<td class="p-8 text-center text-body-sm text-muted-foreground" colspan="3">
								{#if search.query}
									No conversations found matching "{search.query}"
								{:else}
									No conversations available
								{/if}
							</td>
						</tr>
					{:else}
						{#each filteredConversations as conv (conv.id)}
							{@const checked = selectedIds.has(conv.id)}
							<tr
								class="cursor-pointer border-b border-divider transition-colors hover:bg-muted/50 {checked
									? 'bg-muted/75'
									: ''}"
								{...{ [UI_DATA_ATTRS.CONVERSATION_ROW]: conv.id }}
								onclick={(event) => marquee.rowClick(conv.id, event.shiftKey)}
								onmousedown={(event) => marquee.rowMouseDown(conv.id, event)}
							>
								<td class="p-3">
									<Checkbox
										{checked}
										onclick={(event) => {
											event.preventDefault();
											event.stopPropagation();
											marquee.rowClick(conv.id, event.shiftKey);
										}}
									/>
								</td>

								<td class="p-3 text-body-sm">
									<div class="max-w-68 truncate" title={conversationLabel(conv)}>
										{conversationLabel(conv)}
									</div>
								</td>

								<td class="p-3 text-body-sm text-muted-foreground">
									{messageCountMap.get(conv.id) ?? 0}
								</td>
							</tr>
						{/each}
					{/if}
				</tbody>
			</table>
		</ScrollArea>
	</div>

	<div class="flex justify-end gap-2">
		<Button onclick={handleCancel} variant="outline">Cancel</Button>

		<Button disabled={selectedIds.size === 0} onclick={handleConfirm}>
			{mode === 'export' ? 'Export' : 'Import'} ({selectedIds.size})
		</Button>
	</div>
</div>
