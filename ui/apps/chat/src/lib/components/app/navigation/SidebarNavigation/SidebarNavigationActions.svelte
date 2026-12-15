<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { KeyboardShortcutInfo } from '#lib/components/app/index.ts';
	import {
		ICON_CLASS_DEFAULT,
		KEY_HOVER_FILL_CLASS,
		SIDEBAR_ACTIONS_ITEMS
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

<!-- a phone sizes its rows for a thumb, flush one under the other like a list's -->
<div class="{className} flex flex-col md:gap-1">
	{#each actions as item (item.tooltip)}
		{@const isActive = isItemActive(item)}
		{@const itemOnClick = itemClickHandler(item)}

		<div>
			<!-- width stays out of the transition: the row and the rail key differ in width, and
			     animating it would slide the icon between the two -->
			<Button
				aria-label={rail ? item.tooltip : undefined}
				class="w-full min-w-9 justify-between px-2 md:h-control-lg backdrop-blur-none! hover:[&>kbd]:opacity-100 rounded-(--surface-row-radius) max-md:h-12 max-md:rounded-2xl max-md:px-3 max-md:text-body transition-[color,background-color,border-color,box-shadow,opacity]! {rail
					? 'hover:bg-transparent! hover:shadow-none!'
					: ''} {isActive ? 'selected-row-surface text-accent-foreground' : ''}"
				href={item.route}
				onclick={() => {
					// a phone confirms the tap by feel, as a native list does
					if (deviceStore.isMobile) hapticTap();

					itemOnClick?.();
				}}
				size="default"
				variant="ghost"
			>
				<span class="flex min-w-0 items-center {rail ? '' : 'gap-2 px-0.5 max-md:gap-3.5'}">
					{#if rail}
						<!-- the tooltip hangs off the icon, not the row; the spacer pulls it over
						     the row's padding, to where the logo key sits -->
						<Tooltip.Root>
							<Tooltip.Trigger>
								{#snippet child({ props })}
									<span
										{...props}
										class="-ml-2 flex size-9 shrink-0 items-center justify-center rounded-full transition-[background-color,box-shadow] {KEY_HOVER_FILL_CLASS} hover:shadow-(--button-shadow)!"
									>
										{@render itemIcon(item.icon)}
									</span>
								{/snippet}
							</Tooltip.Trigger>

							<Tooltip.Content side={TooltipSide.RIGHT}>
								<p>{item.tooltip}</p>
							</Tooltip.Content>
						</Tooltip.Root>
					{:else}
						{@render itemIcon(item.icon)}

						<span class="min-w-0 truncate opacity-(--sidebar-fade)">{item.tooltip}</span>
					{/if}
				</span>

				{#if !rail && item.keys}
					<KeyboardShortcutInfo keys={item.keys} />
				{/if}
			</Button>
		</div>
	{/each}
</div>
