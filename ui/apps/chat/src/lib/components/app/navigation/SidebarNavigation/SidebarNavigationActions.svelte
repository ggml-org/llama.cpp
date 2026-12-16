<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { KeyboardShortcutInfo } from '#lib/components/app/index.ts';
	import {
		ICON_CLASS_DEFAULT,
		KEY_GAP_REACH_CLASS,
		KEY_HOVER_FILL_CLASS,
		SIDEBAR_ACTIONS_ITEMS,
		SIDEBAR_ROW_HOVER_CLASS
	} from '#lib/constants/index.ts';
	import { SidebarAction, TooltipSide } from '#lib/enums/index.ts';
	import { deviceStore, uiStore } from '#lib/stores/index.ts';
	import type { DesktopIconStripItem } from '#lib/types/index.ts';
	import { hapticTap } from '#lib/utils/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { page } from '$app/state';
	import type { Component } from 'svelte';

	interface Props {
		class: string;
		/** The items to show: the sidebar's own actions unless given. */
		items?: DesktopIconStripItem[];
		/** Show the items as bare icon keys, for the collapsed sidebar's rail. */
		rail?: boolean;
		onAction?: (action: SidebarAction) => void;
		/** Follows a route item, so a phone can open its page behind the sidebar and then close it. */
		onNavigate?: (go: () => Promise<unknown>) => void;
	}

	/** What a tooltip hands its trigger: attributes and handlers, the click handler among them. */
	type TriggerProps = Record<string, unknown> & { onclick?: (event: MouseEvent) => void };

	let {
		class: className,
		items = SIDEBAR_ACTIONS_ITEMS,
		onAction,
		onNavigate,
		rail = false
	}: Props = $props();

	// the models manager stays desktop-only: a phone picks its models in the selector; a phone
	// reaches search from the round key at the top of the sidebar instead. Models and Settings wait
	// behind their settings
	const actions = $derived(
		items.filter(
			(item) =>
				uiStore.isSidebarActionShown(item.action) &&
				(!deviceStore.isMobile ||
					(item.action !== SidebarAction.MANAGE_MODELS && item.action !== SidebarAction.SEARCH))
		)
	);
	/** Click handler of one icon strip item: a sidebar action or a route. */
	function itemClickHandler(item: DesktopIconStripItem): (() => void) | undefined {
		const { action, route } = item;

		if (action) {
			return () => onAction?.(action);
		}

		if (route) {
			return () => (onNavigate ? onNavigate(() => goto(route)) : void goto(route));
		}

		return undefined;
	}

	function isItemActive(item: DesktopIconStripItem): boolean {
		if (item.activeRouteId) {
			return page.route.id === item.activeRouteId;
		}

		if (item.activeRoutePrefix) {
			return !!page.route.id?.startsWith(item.activeRoutePrefix);
		}

		if (item.activeUrlIncludes) {
			return page.url?.hash?.includes(item.activeUrlIncludes) ?? false;
		}

		return false;
	}
</script>

{#snippet itemIcon(IconComponent: Component)}
	<IconComponent class="{ICON_CLASS_DEFAULT} max-md:size-5.5" />
{/snippet}

<!-- one action: a row in the open sidebar, a round key on the rail, where it is the tooltip's trigger -->
{#snippet actionButton(item: DesktopIconStripItem, triggerProps: TriggerProps = {})}
	{@const isActive = isItemActive(item)}
	{@const itemOnClick = itemClickHandler(item)}

	<Button
		{...triggerProps}
		aria-label={rail ? item.tooltip : undefined}
		class="transition-[scale] backdrop-blur-none! {KEY_GAP_REACH_CLASS} {rail
			? `size-9 rounded-full ${KEY_HOVER_FILL_CLASS}`
			: `${SIDEBAR_ROW_HOVER_CLASS} w-full min-w-9 justify-between px-2 md:h-9.5 hover:[&>kbd]:opacity-100 rounded-(--surface-row-radius) max-md:h-12 max-md:rounded-2xl max-md:px-3 max-md:text-body`} {isActive
			? 'selected-row-surface text-accent-foreground'
			: ''}"
		href={item.route}
		onclick={(event: MouseEvent) => {
			triggerProps.onclick?.(event);

			// a phone confirms the tap by feel, as a native list does
			if (deviceStore.isMobile) hapticTap();

			itemOnClick?.();
		}}
		size={rail ? 'icon' : 'default'}
		variant="ghost"
	>
		{#if rail}
			{@render itemIcon(item.icon)}
		{:else}
			<span class="flex min-w-0 items-center gap-2 px-0.5 max-md:gap-3.5">
				{@render itemIcon(item.icon)}

				<span class="min-w-0 truncate opacity-(--sidebar-fade)">{item.tooltip}</span>
			</span>

			{#if item.keys}
				<KeyboardShortcutInfo keys={item.keys} />
			{/if}
		{/if}
	</Button>
{/snippet}

<!-- rows and the rail's round keys keep a slight gap, which each one's reach covers, so the hover fill still passes straight to the next one; a row is a little taller than a key and its gap that much smaller, which keeps each icon in one place -->
<div class="{className} flex flex-col {rail ? 'md:gap-1 md:py-0.5' : 'md:gap-0.5 md:py-px'}">
	{#each actions as item (item.tooltip)}
		<div>
			{#if rail}
				<Tooltip.Root>
					<Tooltip.Trigger>
						{#snippet child({ props })}
							{@render actionButton(item, props)}
						{/snippet}
					</Tooltip.Trigger>

					<Tooltip.Content side={TooltipSide.RIGHT}>
						<p>{item.tooltip}</p>
					</Tooltip.Content>
				</Tooltip.Root>
			{:else}
				{@render actionButton(item)}
			{/if}
		</div>
	{/each}
</div>
