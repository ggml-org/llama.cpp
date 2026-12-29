<!--
	The settings fields as a phone's native inset list: switches, pickers and numbers as rows of
	one group, prompts and choices of one as groups of their own, each help text under its label.
	A change is handed on when it is made: a switch or a pick at once, typed text once it is left.
	Rows given as children close the last group, a feature's own page beside its switch for one.
-->
<script lang="ts">
	import SettingsFieldRevert from './SettingsFieldRevert.svelte';
	import { NativeSelect } from '@ggml-org/llama-ui/app/forms';
	import { InsetList, InsetListRow } from '@ggml-org/llama-ui/app/sheets';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import { Check, FlaskConical, RotateCcw } from '@lucide/svelte';
	import { NUMERIC_FIELDS, SETTINGS_KEYS, SETTINGS_SHEET_TEXT } from '#lib/constants/index.ts';
	import { SettingsFieldBlock, SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { useSettingsFieldDefaults } from '#lib/hooks/use-settings-field-defaults.svelte.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import { settingsReverts } from '#lib/stores/settings-reverts.svelte.ts';
	import { normalizeFloatingPoint } from '#lib/utils/precision.ts';
	import { SETTING_ROW_ATTRIBUTE } from '#lib/utils/settings-search.ts';
	import { type Snippet, tick } from 'svelte';

	interface Props {
		/** Rows of the caller's, at the end of the last group, or in one of their own after a prompt. */
		children?: Snippet;
		/** The subgroup's title, shown above its first group of rows. */
		title?: string;
		fields: SettingsFieldConfig[];
		localConfig: SettingsConfigType;
		onConfigChange: (key: string, value: string | boolean) => void;
		onThemeChange?: (theme: string) => void;
	}

	let { children, fields, localConfig, onConfigChange, onThemeChange, title }: Props = $props();

	/** Rows share a group; a prompt or a choice of one gets a group of its own. */
	type Block =
		| { fields: SettingsFieldConfig[]; kind: SettingsFieldBlock.ROWS }
		| { field: SettingsFieldConfig; kind: SettingsFieldBlock.OWN };

	const fieldDefaults = useSettingsFieldDefaults(() => localConfig);

	let visibleFields = $derived(
		fields.filter((field) => !field.dependsOn || Boolean(localConfig[field.dependsOn]))
	);

	let blocks = $derived.by(() => {
		const result: Block[] = [];

		for (const field of visibleFields) {
			const ownGroup =
				field.type === SettingsFieldType.TEXTAREA ||
				field.type === SettingsFieldType.RADIO ||
				(field.type === SettingsFieldType.INPUT && !isNumeric(field));

			if (ownGroup) {
				result.push({ field, kind: SettingsFieldBlock.OWN });

				continue;
			}

			const last = result[result.length - 1];

			if (last?.kind === SettingsFieldBlock.ROWS) last.fields.push(field);
			else result.push({ fields: [field], kind: SettingsFieldBlock.ROWS });
		}

		return result;
	});

	function isNumeric(field: SettingsFieldConfig): boolean {
		return field.isPositiveInteger || NUMERIC_FIELDS.includes(field.key);
	}

	// a prompt alone in a subgroup of its own name needs the name only once
	function ownCaption(field: SettingsFieldConfig): string | null {
		return title && field.label.toLowerCase() === title.toLowerCase() ? null : field.label;
	}

	const helpOf = fieldDefaults.helpOf;

	function valueOf(key: string): string {
		return String(localConfig[key] ?? '');
	}

	// typed text is handed on once the field is left; a value that was not taken (not a number,
	// invalid JSON) or was adjusted gives way to the saved one
	function handleTextChange(
		event: Event & { currentTarget: HTMLInputElement | HTMLTextAreaElement }
	) {
		const input = event.currentTarget;
		const key = input.name;

		// a field left as it was commits nothing, and once the change has committed the blur
		// after it finds the value in place
		if (input.value === valueOf(key)) return;

		onConfigChange(key, input.value);
		// at once, so the blur that follows a change sees the value the change left
		input.value = valueOf(key);
		void tick().then(() => (input.value = valueOf(key)));
	}

	// the value before the reset is the one to offer back, so it is held before the reset writes
	function resetToDefault(key: string) {
		settingsReverts.record(key, settingsStore.config[key]);
		settingsStore.resetParameterToServerDefault(key);
		onConfigChange(key, '');
	}
</script>

{#if blocks.length > 0}
	<div class="flex flex-col gap-1.5">
		{#if title}
			<h3 class="inset-list-title">{title}</h3>
		{/if}

		<div class="flex flex-col gap-6">
			{#each blocks as block, index (block.kind === SettingsFieldBlock.OWN ? block.field.key : `${block.kind}-${index}`)}
				{#if block.kind === SettingsFieldBlock.ROWS}
					<InsetList>
						{#each block.fields as field (field.key)}
							{#if field.type === SettingsFieldType.CHECKBOX}
								{@render switchRow(field)}
							{:else if field.type === SettingsFieldType.SELECT}
								{@render selectRow(field)}
							{:else}
								{@render numberRow(field)}
							{/if}
						{/each}

						{#if index === blocks.length - 1}
							{@render children?.()}
						{/if}
					</InsetList>
				{:else}
					{@const field = block.field}
					{@const help = helpOf(field)}
					{@const showCaption = index > 0 || ownCaption(field) !== null}

					<div class="flex flex-col gap-1.5" {...{ [SETTING_ROW_ATTRIBUTE]: field.key }}>
						{#if showCaption}
							<h3
								class={[
									title ? 'inset-list-caption' : 'inset-list-title',
									'flex items-center gap-1.5'
								]}
							>
								{field.label}

								{#if field.isExperimental}
									<FlaskConical class="size-icon-sm" />
								{/if}
							</h3>
						{/if}

						<InsetList>
							{#if field.type === SettingsFieldType.TEXTAREA}
								<Textarea
									aria-label={field.label}
									class="min-h-32 resize-none rounded-none border-0! bg-transparent! px-4 py-3 text-body shadow-none! focus-visible:ring-0 dark:bg-transparent!"
									name={field.key}
									onblur={handleTextChange}
									onchange={handleTextChange}
									placeholder={field.placeholder ?? ''}
									value={valueOf(field.key)}
								/>

								{#if field.key === SETTINGS_KEYS.SYSTEM_MESSAGE}
									<InsetListRow as="label" bodyClass="gap-8 py-3">
										<span class="flex-1">{SETTINGS_SHEET_TEXT.SHOW_SYSTEM_MESSAGE}</span>

										<Switch
											checked={Boolean(localConfig[SETTINGS_KEYS.SHOW_SYSTEM_MESSAGE])}
											onCheckedChange={(checked) =>
												onConfigChange(SETTINGS_KEYS.SHOW_SYSTEM_MESSAGE, checked)}
											size="lg"
										/>
									</InsetListRow>
								{/if}
							{:else if field.type === SettingsFieldType.RADIO && field.radioOptions}
								{@const radioOptions = field.radioOptions}
								{@const currentMode =
									radioOptions.find((option: { key: string; value: string }) =>
										Boolean(localConfig[option.key])
									)?.value ?? radioOptions[0].value}

								{#each radioOptions as option (option.value)}
									<!-- an option's name can run to two lines, so the row grows with it -->
									<InsetListRow
										aria-pressed={option.value === currentMode}
										bodyClass="gap-4 py-3"
										onclick={() => {
											for (const opt of radioOptions)
												onConfigChange(opt.key, opt.value === option.value);
										}}
									>
										<span class="flex flex-1 items-center gap-1.5 leading-snug">
											{option.label}

											{#if option.isExperimental}
												<FlaskConical class="size-icon-sm text-muted-foreground" />
											{/if}
										</span>

										{#if option.value === currentMode}
											<Check class="size-4 text-(--action-primary)" />
										{/if}
									</InsetListRow>
								{/each}
							{:else}
								<!-- text: a key, a name, a language; typed on a line of its own -->
								<input
									aria-label={field.label}
									autocomplete={field.isPrivate ? 'new-password' : 'off'}
									class="min-h-12 w-full border-0 bg-transparent px-4 text-body shadow-none outline-none placeholder:text-muted-foreground focus:ring-0"
									name={field.key}
									onblur={handleTextChange}
									onchange={handleTextChange}
									placeholder={field.placeholder ?? ''}
									type={field.isPrivate ? 'password' : 'text'}
									value={valueOf(field.key)}
								/>
							{/if}
						</InsetList>

						{#if help}
							<!-- eslint-disable-next-line svelte/no-at-html-tags -- help text comes from the settings registry -->
							<p class="inset-list-caption">{@html help}</p>
						{/if}
					</div>
				{/if}
			{/each}

			{#if children && blocks[blocks.length - 1].kind !== SettingsFieldBlock.ROWS}
				<InsetList>{@render children()}</InsetList>
			{/if}
		</div>
	</div>
{/if}

{#snippet rowLabel(field: SettingsFieldConfig)}
	{@const help = helpOf(field)}

	<span class="flex min-w-0 flex-1 flex-col gap-0.5 py-3">
		<span class="flex items-center gap-1.5">
			{field.label}

			{#if field.isExperimental}
				<FlaskConical class="size-icon-sm shrink-0 text-muted-foreground" />
			{/if}
		</span>

		{#if help}
			<!-- eslint-disable-next-line svelte/no-at-html-tags -- help text comes from the settings registry -->
			<span class="text-caption text-muted-foreground">{@html help}</span>
		{/if}
	</span>
{/snippet}

{#snippet switchRow(field: SettingsFieldConfig)}
	{@const locked = fieldDefaults.isLocked(field)}

	<InsetListRow
		{...{ [SETTING_ROW_ATTRIBUTE]: field.key }}
		as="label"
		bodyClass={['gap-8', field.dependsOn && 'pl-4']}
		class={locked ? 'cursor-default opacity-60' : undefined}
	>
		{@render rowLabel(field)}

		<!-- bound to the config both ways, so a change that is asked about first shows its saved value until it is saved -->
		<Switch
			bind:checked={
				() => fieldDefaults.isForcedOn(field) || Boolean(localConfig[field.key]),
				(checked) => onConfigChange(field.key, checked)
			}
			disabled={locked}
			size="lg"
		/>
	</InsetListRow>
{/snippet}

{#snippet selectRow(field: SettingsFieldConfig)}
	<InsetListRow {...{ [SETTING_ROW_ATTRIBUTE]: field.key }} as="div" bodyClass="gap-4">
		{@render rowLabel(field)}

		<SettingsFieldRevert fieldKey={field.key} />

		<NativeSelect
			label={field.label}
			onValueChange={(value) => {
				if (field.key === SETTINGS_KEYS.THEME && value && onThemeChange) onThemeChange(value);
				else onConfigChange(field.key, value);
			}}
			options={(field.options ?? []).map((option: { value: string; label: string }) => ({
				label: option.label,
				value: option.value
			}))}
			value={valueOf(field.key)}
			variant="inset"
		/>
	</InsetListRow>
{/snippet}

{#snippet numberRow(field: SettingsFieldConfig)}
	{@const custom = fieldDefaults.isCustom(field)}
	{@const serverDefault = fieldDefaults.serverDefaults[field.key]}

	<InsetListRow {...{ [SETTING_ROW_ATTRIBUTE]: field.key }} as="div" bodyClass="gap-3">
		{@render rowLabel(field)}

		<SettingsFieldRevert fieldKey={field.key} />

		{#if custom}
			<button
				aria-label={SETTINGS_SHEET_TEXT.RESET_FIELD(field.label)}
				class="flex size-7 shrink-0 items-center justify-center rounded-full text-muted-foreground active:bg-(--surface-pressed)"
				onclick={() => resetToDefault(field.key)}
				type="button"
			>
				<RotateCcw class="size-3.5" />
			</button>
		{/if}

		<!-- 16px at least, or iOS zooms the page in on focus -->
		<input
			aria-label={field.label}
			autocomplete="off"
			class={[
				'h-9 w-20 shrink-0 rounded-lg border-0 bg-(--surface-muted) px-2.5 text-right text-body tabular-nums shadow-none outline-none placeholder:text-muted-foreground focus:ring-1 focus:ring-(--line-focus)',
				custom && 'text-foreground'
			]}
			inputmode="decimal"
			name={field.key}
			onblur={handleTextChange}
			onchange={handleTextChange}
			placeholder={serverDefault != null
				? String(normalizeFloatingPoint(serverDefault))
				: (field.placeholder ?? '')}
			type="text"
			value={valueOf(field.key)}
		/>
	</InsetListRow>
{/snippet}
