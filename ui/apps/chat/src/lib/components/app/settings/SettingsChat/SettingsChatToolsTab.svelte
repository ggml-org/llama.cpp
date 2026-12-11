<script lang="ts">
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { ChevronDown, ChevronRight } from '@lucide/svelte';
	import { TruncatedText } from '#lib/components/app/index.ts';
	import {
		ICON_CLASS_DEFAULT,
		TOOL_ENVIRONMENT_UI,
		TOOL_SETTINGS_TEXT,
		TOOL_SHOWN_ARG_PICK
	} from '#lib/constants/index.ts';
	import { toolEnvironment, useToolSettings } from '#lib/hooks/use-tool-settings.svelte.ts';
	import { conversationsStore, permissionsStore, toolsStore } from '#lib/stores/index.ts';
	import { getToolArgNames, getToolDisplay } from '#lib/utils/index.ts';
	import { SvelteSet } from 'svelte/reactivity';

	const toolSettings = useToolSettings();

	let expandedGroups = new SvelteSet<string>();
	let groups = $derived(toolSettings.groups);

	function toggleExpanded(key: string) {
		if (expandedGroups.has(key)) {
			expandedGroups.delete(key);
		} else {
			expandedGroups.add(key);
		}
	}
</script>

{#if groups.length === 0}
	<div class="py-8 text-center text-body-sm text-muted-foreground">
		{TOOL_SETTINGS_TEXT.NO_TOOLS}
	</div>
{:else}
	<div class="space-y-2">
		<p class="text-body-sm text-muted-foreground">
			{toolSettings.scopeNote}
		</p>

		{#each groups as group (group.key)}
			{@const isExpanded = expandedGroups.has(group.key)}
			<Collapsible.Root onOpenChange={() => toggleExpanded(group.key)} open={isExpanded}>
				<Collapsible.Trigger
					class="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-body-sm hover:bg-muted/50"
				>
					{#if isExpanded}
						<ChevronDown class="size-icon-sm shrink-0" />
					{:else}
						<ChevronRight class="size-icon-sm shrink-0" />
					{/if}

					{@const member = group.members[0]}
					{@const GroupIdentity = toolsStore.getGroupIdentity(member)}

					<span class="inline-flex min-w-0 items-center gap-1.5 font-medium">
						{#if GroupIdentity && member.serverId}
							<GroupIdentity groupId={member.serverId} label={group.label} />
						{:else}
							<TruncatedText class="font-medium" text={group.label} />
						{/if}
					</span>

					<!-- the tools that will run, of all the group's tools -->
					<span class="ml-auto shrink-0 text-caption text-muted-foreground tabular-nums">
						{group.tools.filter((entry) => conversationsStore.preferences.isToolActive(entry))
							.length}/{group.tools.length} tools
					</span>

					<!-- the category is switched on and off as a whole; its tools keep their checkboxes -->
					<Switch
						bind:checked={
							() => toolSettings.isGroupChecked(group), () => toolSettings.toggleGroup(group)
						}
						aria-label="Enable {group.label}"
						onclick={(event) => event.stopPropagation()}
					/>
				</Collapsible.Trigger>

				<Collapsible.Content>
					<div class="ml-4 border-l border-border/50 pl-2">
						<!-- Header row -->
						<div class="flex items-center gap-2 px-2 py-1 text-caption text-muted-foreground">
							<span class="min-w-0 flex-1">Tool</span>

							<span class="w-16 shrink-0 text-center">Enabled</span>

							<span class="w-20 shrink-0 text-center">Always allow</span>

							<span
								class="w-32 shrink-0"
								title="The argument a call's line shows when the call has it"
							>
								Shown argument
							</span>
						</div>

						{#each group.tools as entry (entry.key)}
							{@const toolName = entry.definition.function.name}
							{@const display = getToolDisplay(entry)}
							{@const displayLabel = display.label}
							{@const IconComponent = display.icon}
							<!-- a tool whose Computer or MCP server is off is off too, and waits for it -->
							{@const isParentOff = conversationsStore.preferences.isToolParentDisabled(entry)}
							{@const isEnabled = conversationsStore.preferences.isToolActive(entry)}
							{@const permissionKey = entry.key}
							{@const isAlwaysAllowed = permissionsStore.hasTool(permissionKey)}
							{@const shownArg = toolSettings.shownArgPick(toolName)}
							{@const environment = toolEnvironment(entry)}

							<div
								class="flex items-center gap-2 rounded px-2 py-1.5 text-body-sm hover:bg-muted/50"
							>
								<span class="flex min-w-0 flex-1 items-center gap-1.5">
									{#if IconComponent}
										<IconComponent class={ICON_CLASS_DEFAULT} />
									{/if}

									<TruncatedText class="min-w-0" showTooltip={true} text={displayLabel} />

									{#if environment}
										{@const where = TOOL_ENVIRONMENT_UI[environment]}

										<span
											class="flex shrink-0 items-center gap-1 text-caption text-muted-foreground"
											title={where.description}
										>
											<where.icon class="size-icon-sm" />

											{where.label}
										</span>
									{/if}
								</span>

								<div class="flex w-16 shrink-0 justify-center">
									<Checkbox
										bind:checked={
											() => isEnabled,
											() => void conversationsStore.preferences.toggleTool(entry.key)
										}
										class={ICON_CLASS_DEFAULT}
										disabled={isParentOff}
									/>
								</div>

								<div class="flex w-20 shrink-0 justify-center">
									<Checkbox
										checked={isAlwaysAllowed}
										class={ICON_CLASS_DEFAULT}
										onCheckedChange={() => {
											if (isAlwaysAllowed) {
												permissionsStore.revokeTool(permissionKey);
											} else {
												permissionsStore.allowTool(permissionKey);
											}
										}}
									/>
								</div>

								<div class="w-32 shrink-0">
									<Select.Root
										onValueChange={(value) => toolSettings.setShownArg(toolName, value)}
										type="single"
										value={shownArg}
									>
										<Select.Trigger
											aria-label="Argument shown for {displayLabel}"
											class="h-7 w-full px-2 text-caption"
											size="sm"
										>
											<span class="truncate">
												{shownArg === TOOL_SHOWN_ARG_PICK.DEFAULT
													? TOOL_SETTINGS_TEXT.SHOWN_ARG_DEFAULT
													: toolSettings.shownArgLabel(shownArg)}
											</span>
										</Select.Trigger>

										<Select.Content>
											<Select.Item
												label={toolSettings.shownArgLabel(TOOL_SHOWN_ARG_PICK.DEFAULT)}
												value={TOOL_SHOWN_ARG_PICK.DEFAULT}
											>
												{toolSettings.shownArgLabel(TOOL_SHOWN_ARG_PICK.DEFAULT)}
											</Select.Item>

											<Select.Item
												label={TOOL_SETTINGS_TEXT.SHOWN_ARG_NONE}
												value={TOOL_SHOWN_ARG_PICK.NONE}
											>
												{TOOL_SETTINGS_TEXT.SHOWN_ARG_NONE}
											</Select.Item>

											{#each getToolArgNames(entry.definition) as arg (arg)}
												<Select.Item label={arg} value={arg}>
													<span class="font-mono">{arg}</span>
												</Select.Item>
											{/each}
										</Select.Content>
									</Select.Root>
								</div>
							</div>
						{/each}
					</div>
				</Collapsible.Content>
			</Collapsible.Root>
		{/each}
	</div>
{/if}
