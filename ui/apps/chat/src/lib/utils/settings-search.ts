import { isSettingShownOn } from './config-helpers';
import type { SettingsAdvancedSection } from '#lib/constants/index.ts';

/** The words a setting must all have to match, lowercased. */
function queryWords(query: string): string[] {
	return query.toLowerCase().split(/\s+/).filter(Boolean);
}

function hasEveryWord(words: string[], texts: (string | undefined)[]): boolean {
	const haystack = texts.filter(Boolean).join(' ').toLowerCase();

	return words.every((word) => haystack.includes(word));
}

/**
 * The sections, groups and settings a query finds, in the order given, or none for an empty query.
 * A setting matches on its label, its help, its group's title and its section's title, so "voice"
 * finds every voice setting; a section that draws its own page matches on its title. A setting
 * for another kind of device is left out.
 */
export function searchSettingsSections(
	sections: SettingsAdvancedSection[],
	query: string,
	isMobile: boolean
): SettingsAdvancedSection[] {
	const words = queryWords(query);

	if (words.length === 0) return [];

	return sections.flatMap((section): SettingsAdvancedSection[] => {
		if (section.hasOwnPage) {
			return hasEveryWord(words, [section.title]) ? [{ ...section, fields: [], groups: [] }] : [];
		}

		const groups = section.groups
			.map((group) => ({
				...group,
				fields: group.fields.filter(
					(field) =>
						isSettingShownOn(field, isMobile) &&
						hasEveryWord(words, [section.title, group.title, field.label, field.help])
				)
			}))
			.filter((group) => group.fields.length > 0);

		return groups.length > 0
			? [{ ...section, fields: groups.flatMap((group) => group.fields), groups }]
			: [];
	});
}

/** How long a revealed setting's label stays tinted, fading back to its own colour. */
const SETTING_REVEAL_TINT_MS = 1600;

/** Marks a phone sheet's row with the setting it holds, the controls there having no ids. */
export const SETTING_ROW_ATTRIBUTE = 'data-setting';

/**
 * Brings a setting into view where it is drawn: scrolls it to the middle and tints its label for a
 * moment, so the eye finds it after a jump. The dialog also gives its control the focus; the phone
 * sheet doesn't, or the keyboard would cover it.
 */
export function revealSetting(key: string, focus = true): void {
	const escaped = CSS.escape(key);
	const control = document.getElementById(key);
	const row = document.querySelector<HTMLElement>(`[${SETTING_ROW_ATTRIBUTE}="${escaped}"]`);

	(control ?? row)?.scrollIntoView({ block: 'center' });

	if (focus) control?.focus({ preventScroll: true });

	(document.querySelector(`label[for="${escaped}"]`) ?? row)?.animate(
		[{ color: 'var(--action-primary)' }, {}],
		{ duration: SETTING_REVEAL_TINT_MS, easing: 'ease-out' }
	);
}
