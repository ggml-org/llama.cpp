// Guards the gauge's two voices: its meter is blue while the window is simply being used, while
// its numbers wear the panel's own ink and take a colour only once there is something to say.

import {
	colorLevelBgClass,
	colorLevelFromPercent,
	colorLevelValueTextClass
} from '#lib/components/app/chat/ChatForm/ChatFormContextGauge/context-gauge.ts';
import { ColorLevel } from '#lib/enums/index.ts';
import { describe, expect, it } from 'vitest';

describe('context gauge colours', () => {
	it('reads the states from the thresholds the window runs out at', () => {
		expect(colorLevelFromPercent(50)).toBe(ColorLevel.OK);
		expect(colorLevelFromPercent(79)).toBe(ColorLevel.OK);
		expect(colorLevelFromPercent(80)).toBe(ColorLevel.WARNING);
		expect(colorLevelFromPercent(95)).toBe(ColorLevel.CRITICAL);
		expect(colorLevelFromPercent(null)).toBe(ColorLevel.NEUTRAL);
	});

	it('keeps the numbers in the panel’s ink while the window is only being used', () => {
		expect(colorLevelValueTextClass(ColorLevel.OK)).toBe('text-foreground');
		expect(colorLevelValueTextClass(ColorLevel.NEUTRAL)).toBe('text-foreground');
	});

	it('alarms the numbers as the window runs short', () => {
		expect(colorLevelValueTextClass(ColorLevel.WARNING)).toBe('text-fg-warning');
		expect(colorLevelValueTextClass(ColorLevel.CRITICAL)).toBe('text-fg-danger');
	});

	it('leaves the meter blue where the numbers are plain', () => {
		expect(colorLevelBgClass(ColorLevel.OK)).toBe('bg-fill-info');
	});
});
