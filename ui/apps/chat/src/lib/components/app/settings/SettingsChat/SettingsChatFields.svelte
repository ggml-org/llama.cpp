<script lang="ts">
	import SettingsFieldRevert from './SettingsFieldRevert.svelte';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import * as RadioGroup from '@ggml-org/llama-ui/ui/radio-group';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import { FlaskConical, RotateCcw } from '@lucide/svelte';
	import {
		SettingsChatParameterSourceIndicator,
		SettingsInfoTooltip
	} from '#lib/components/app/settings/index.ts';
	import {
		ICON_CLASS_DEFAULT,
		ICON_CLASS_SM,
		SETTING_CONFIG_INFO,
		SETTINGS_KEYS
	} from '#lib/constants/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { useSettingsFieldDefaults } from '#lib/hooks/use-settings-field-defaults.svelte.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import { settingsReverts } from '#lib/stores/settings-reverts.svelte.ts';
	import { normalizeFloatingPoint } from '#lib/utils/precision.ts';
	import type { Component } from 'svelte';
	import { tick } from 'svelte';

	interface Props {
		fields: SettingsFieldConfig[];
		localConfig: SettingsConfigType;
		onConfigChange: (key: string, value: string | boolean) => void;
		onThemeChange?: (theme: string) => void;
	}

	let { fields, localConfig, onConfigChange, onThemeChange }: Props = $props();

	const fieldDefaults = useSettingsFieldDefaults(() => localConfig);
	let currentModelParams = $derived(fieldDefaults.serverDefaults);

	// typed text is handed on once the field is left; a value that was not taken (not a number,
	// invalid JSON) or was adjusted gives way to the committed one. Leaving the field fires both
	// change and blur, and closing the dialog while the field holds focus fires blur alone, so
	// both hand the text on
	function handleTextChange(
		event: Event & { currentTarget: HTMLInputElement | HTMLTextAreaElement }
	) {
		const input = event.currentTarget;
		const key = input.name;
		const stored = String(localConfig[key] ?? '');

		// a field left as it was commits nothing, and once the change has committed the blur
		// after it finds the value in place
		if (input.value === stored) return;

		onConfigChange(key, input.value);
		// at once, so the blur that follows a change sees the value the change left
		input.value = String(localConfig[key] ?? '');
		void tick().then(() => (input.value = String(localConfig[key] ?? '')));
	}

	// the value before the reset is the one to offer back, so it is held before the reset writes
	function resetToDefault(key: string) {
		settingsReverts.record(key, settingsStore.config[key]);
		settingsStore.resetParameterToServerDefault(key);
		onConfigChange(key, '');
	}

	// the Revert button's room inside a field, and the reset-to-default's shift beside it
	const REVERT_ROOM_CLASS = 'pr-24';
	const RESET_BESIDE_REVERT_CLASS = 'right-24';

	// the Revert button sits inside a field's right end, so the field keeps room for it
	function revertActive(field: SettingsFieldConfig): boolean {
		return settingsReverts.entry(field.key) !== undefined;
	}

	function rightPaddingClass(field: SettingsFieldConfig, isCustomRealTime: boolean): string {
		if (revertActive(field)) return REVERT_ROOM_CLASS;

		return isCustomRealTime ? 'pr-8' : '';
	}
</script>

{#each fields as field (field.key)}
	{#if !field.dependsOn || Boolean(localConfig[field.dependsOn])}
		<div class="space-y-2">
			{#if field.type === SettingsFieldType.INPUT}
				{@const currentValue = String(localConfig[field.key] ?? '')}
				{@const isCustomRealTime = fieldDefaults.isCustom(field)}

				<div class="flex items-center gap-2">
					<Label class="flex items-center gap-1.5 text-label" for={field.key}>
						{field.label}

						{#if field.isExperimental}
							<FlaskConical class="size-icon-sm text-muted-foreground" />
						{/if}
					</Label>

					{#if field.details}
						<SettingsInfoTooltip text={field.details} />
					{/if}

					{#if isCustomRealTime}
						<SettingsChatParameterSourceIndicator />
					{/if}
				</div>

				<div class="relative w-full">
					<Input
						autocomplete={field.isPrivate ? 'new-password' : 'off'}
						id={field.key}
						type={field.isPrivate ? 'password' : field.isPositiveInteger ? 'number' : 'text'}
						{...field.isPositiveInteger
							? {
									min: String(field.min ?? 1),
									step: '1',
									...(field.max != null ? { max: String(field.max) } : {})
								}
							: {}}
						class="w-full {rightPaddingClass(field, isCustomRealTime)}"
						name={field.key}
						onblur={handleTextChange}
						onchange={handleTextChange}
						placeholder={currentModelParams[field.key] != null
							? `Default: ${normalizeFloatingPoint(currentModelParams[field.key])}`
							: (field.placeholder ?? '')}
						value={currentValue}
					/>

					{#if isCustomRealTime}
						<button
							aria-label="Reset to default"
							class="absolute top-1/2 {revertActive(field)
								? RESET_BESIDE_REVERT_CLASS
								: 'right-2'} inline-flex size-5 -translate-y-1/2 items-center justify-center rounded transition-colors hover:bg-muted"
							onclick={() => resetToDefault(field.key)}
							title="Reset to default"
							type="button"
						>
							<RotateCcw class="size-icon-xs" />
						</button>
					{/if}

					<SettingsFieldRevert
						class="absolute top-1/2 right-2 -translate-y-1/2"
						fieldKey={field.key}
					/>
				</div>

				{#if field.help || SETTING_CONFIG_INFO[field.key]}
					<p class="mt-1 text-caption text-muted-foreground">
						{@html field.help || SETTING_CONFIG_INFO[field.key]}
					</p>
				{/if}
			{:else if field.type === SettingsFieldType.TEXTAREA}
				<div class="flex items-center justify-between gap-4">
					{#if field.label}
						<Label class="block flex items-center gap-1.5 text-label" for={field.key}>
							{field.label}

							{#if field.isExperimental}
								<FlaskConical class="size-icon-sm text-muted-foreground" />
							{/if}
						</Label>
					{/if}

					<SettingsFieldRevert fieldKey={field.key} />
				</div>

				<Textarea
					class="min-h-40 w-full md:max-w-3xl"
					id={field.key}
					name={field.key}
					onblur={handleTextChange}
					onchange={handleTextChange}
					placeholder={field.placeholder ?? ''}
					value={String(localConfig[field.key] ?? '')}
				/>

				{#if field.help || SETTING_CONFIG_INFO[field.key]}
					<p class="mt-1 text-caption text-muted-foreground">
						{field.help || SETTING_CONFIG_INFO[field.key]}
					</p>
				{/if}

				{#if field.key === SETTINGS_KEYS.SYSTEM_MESSAGE}
					<div class="mt-3 flex items-center justify-between gap-12">
						<Label class="cursor-pointer text-body-sm font-normal" for="showSystemMessage">
							Show in conversations
						</Label>

						<Switch
							checked={Boolean(localConfig.showSystemMessage ?? true)}
							id="showSystemMessage"
							onCheckedChange={(checked) =>
								onConfigChange(SETTINGS_KEYS.SHOW_SYSTEM_MESSAGE, Boolean(checked))}
							size="md"
						/>
					</div>
				{/if}
			{:else if field.type === SettingsFieldType.SELECT}
				{@const selectedOption = field.options?.find(
					(opt: { value: string; label: string; icon?: Component }) =>
						opt.value === localConfig[field.key]
				)}
				{@const currentValue = localConfig[field.key]}
				{@const isCustomRealTime = fieldDefaults.isCustom(field)}

				<div class="flex items-center gap-2">
					<Label class="flex items-center gap-1.5 text-label" for={field.key}>
						{field.label}

						{#if field.isExperimental}
							<FlaskConical class="size-icon-sm text-muted-foreground" />
						{/if}
					</Label>

					{#if field.details}
						<SettingsInfoTooltip text={field.details} />
					{/if}

					{#if isCustomRealTime}
						<SettingsChatParameterSourceIndicator />
					{/if}

					<SettingsFieldRevert class="ml-auto" fieldKey={field.key} />
				</div>

				<Select.Root
					onValueChange={(value) => {
						if (field.key === SETTINGS_KEYS.THEME && value && onThemeChange) {
							onThemeChange(value);
						} else {
							onConfigChange(field.key, value);
						}
					}}
					type="single"
					value={currentValue}
				>
					<div class="relative w-full md:w-auto">
						<Select.Trigger class="w-full">
							<div class="flex items-center gap-2">
								{#if selectedOption?.icon}
									{@const IconComponent = selectedOption.icon}
									<IconComponent class={ICON_CLASS_SM} />
								{/if}

								{selectedOption?.label || `Select ${field.label.toLowerCase()}`}
							</div>
						</Select.Trigger>

						{#if isCustomRealTime}
							<button
								aria-label="Reset to default"
								class="absolute top-1/2 right-8 inline-flex size-5 -translate-y-1/2 items-center justify-center rounded transition-colors hover:bg-muted"
								onclick={() => resetToDefault(field.key)}
								title="Reset to default"
								type="button"
							>
								<RotateCcw class="size-icon-xs" />
							</button>
						{/if}
					</div>

					<Select.Content>
						{#if field.options}
							{#each field.options as option (option.value)}
								<Select.Item label={option.label} value={option.value}>
									<div class="flex items-center gap-2">
										{#if option.icon}
											{@const IconComponent = option.icon}
											<IconComponent class={ICON_CLASS_DEFAULT} />
										{/if}
										{option.label}
									</div>
								</Select.Item>
							{/each}
						{/if}
					</Select.Content>
				</Select.Root>

				{#if field.help || SETTING_CONFIG_INFO[field.key]}
					<p class="mt-1 text-caption text-muted-foreground">
						{field.help || SETTING_CONFIG_INFO[field.key]}
					</p>
				{/if}
			{:else if field.type === SettingsFieldType.RADIO && field.radioOptions}
				{@const radioOptions = field.radioOptions}
				{@const currentMode =
					radioOptions.find((o: { key: string }) => Boolean(localConfig[o.key]))?.value ??
					radioOptions[0].value}

				<Label class="flex items-center gap-1.5 text-label mb-4">
					{field.label}

					{#if field.isExperimental}
						<FlaskConical class="size-icon-sm text-muted-foreground" />
					{/if}
				</Label>

				<RadioGroup.Root
					class="gap-4"
					onValueChange={(value) => {
						for (const opt of radioOptions) {
							onConfigChange(opt.key, opt.value === value);
						}
					}}
					value={currentMode}
				>
					{#each radioOptions as opt (opt.value)}
						{@const itemId = `${field.key}-${opt.value}`}
						<div class="flex items-center gap-2">
							<RadioGroup.Item id={itemId} value={opt.value} />

							<Label
								class="flex cursor-pointer items-center gap-1.5 text-body-sm font-normal"
								for={itemId}
							>
								{opt.label}

								{#if opt.isExperimental}
									<FlaskConical class="size-icon-sm text-muted-foreground" />
								{/if}
							</Label>
						</div>
					{/each}
				</RadioGroup.Root>

				{#if field.help || SETTING_CONFIG_INFO[field.key]}
					<p class="text-caption text-muted-foreground">
						{field.help || SETTING_CONFIG_INFO[field.key]}
					</p>
				{/if}
			{:else if field.type === SettingsFieldType.CHECKBOX}
				<div class="flex items-center justify-between gap-12">
					<div class="space-y-1.5">
						<label
							class="flex items-center gap-1.5 text-label leading-none {fieldDefaults.isLocked(
								field
							)
								? 'cursor-default opacity-80'
								: 'cursor-pointer'}"
							for={field.key}
						>
							{field.label}

							{#if field.isExperimental}
								<FlaskConical class="size-icon-sm text-muted-foreground" />
							{/if}
						</label>

						{#if fieldDefaults.helpOf(field)}
							<p class="text-caption text-muted-foreground">
								{fieldDefaults.helpOf(field)}
							</p>
						{/if}
					</div>

					<div class="flex items-center gap-2">
						<!-- bound to the config both ways, so a change that is asked about first shows its saved value until it is saved -->
						<Switch
							bind:checked={
								() => fieldDefaults.isForcedOn(field) || Boolean(localConfig[field.key]),
								(checked) => onConfigChange(field.key, checked)
							}
							disabled={fieldDefaults.isLocked(field)}
							id={field.key}
							size="md"
						/>
					</div>
				</div>
			{/if}
		</div>
	{/if}
{/each}
