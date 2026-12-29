/**
 * deviceStore - Browser environment signals
 *
 * Device capabilities, OS theme and viewport in one class store:
 * deviceStore.isMobile, deviceStore.isAppWindow, deviceStore.isApplePlatform / isIOSDevice / isIOSSafari / isWKWebView /
 * isMacSafari / isDesktopChromium / isStandalone / isWindowControlsOverlay / supportsWindowControlsOverlay /
 * isDesktopWebApp / titlebarLayout, deviceStore.systemTheme.isDark.
 *
 * UA-derived flags are static for the session; isStandalone and systemTheme
 * track live media query changes.
 */

import { DEFAULT_MOBILE_BREAKPOINT, MEDIA_QUERIES } from '#lib/constants/index.ts';
import { TitlebarLayout } from '#lib/enums/index.ts';
import { browser } from '$app/env';
import { createSubscriber, MediaQuery } from 'svelte/reactivity';

/**
 * iOS UA token detection.
 *
 * iPadOS 13+ ships a desktop macOS UA, so 'iPad' is no longer present in it;
 * a Macintosh UA combined with touch support is treated as an iPad instead.
 * Third-party iOS browsers (Chrome, Firefox, Edge) and in-app WKWebViews all
 * run on WKWebView and emit their own tokens (CriOS/FxiOS/EdgiOS/GSA) instead
 * of the trailing 'Safari/' the Safari app keeps.
 */
const UA_PATTERNS = {
	ANDROID: /Android/,
	/** Chromium-based browsers (Chrome, Edge, Opera, Brave); iOS ones say CriOS/EdgiOS instead. */
	CHROMIUM: /Chrome\//,
	IOS_PHONE: /iPhone|iPod/,
	MACINTOSH: /Macintosh/,
	/** Desktop browsers whose UA also carries 'Safari/' (Chromium-based ones) or mimics macOS. */
	NON_SAFARI_DESKTOP: /Chrome|Chromium|Edg|OPR|Firefox/,
	SAFARI: /Safari/,
	WEBVIEW_IOS: /CriOS|FxiOS|EdgiOS|GSA/
} as const;
const MOBILE_WEBVIEW_ATTRIBUTE = 'data-mobile-webview';

class DeviceStore {
	/** macOS, iOS or iPadOS, where shortcuts take Cmd instead of Ctrl. */
	readonly isApplePlatform: boolean = false;
	/** A native app's web view, such as the Llama app's chat window: WebKit with no browser's 'Safari/' token in its UA. */
	readonly isAppWindow: boolean = false;
	/** A Chromium-based browser on a desktop OS, where an install opens in a window of its own. */
	readonly isDesktopChromium: boolean = false;
	/** Any iOS/iPadOS device, regardless of which app or browser embeds the page. */
	readonly isIOSDevice: boolean = false;
	/** The Safari browser app on iOS, excluding other iOS browsers and WKWebViews. */
	readonly isIOSSafari: boolean = false;
	/** The Safari browser on macOS, excluding Chromium-based browsers and Firefox. */
	readonly isMacSafari: boolean = false;
	/** PWA standalone mode: the page was launched from the home screen icon, or from the
	 *  Dock or app list as a desktop install, with or without the window controls overlay. */
	isStandalone = $state(false);
	/** A desktop install whose page runs under the title bar, beside the window buttons, in any
	 *  browser that offers it; the user can put the title bar back, which turns it off. */
	isWindowControlsOverlay = $state(false);
	/** Any WKWebView context on iOS: in-app browsers, embedded web views, and the
	 *  third-party iOS browsers (all of which share the WKWebView engine). */
	readonly isWKWebView: boolean = false;
	/** The browser can give an install's title bar to the page (window controls overlay), whether
	 *  or not it does right now. */
	readonly supportsWindowControlsOverlay: boolean = false;
	/** OS color scheme preference; the user override lives in settingsStore. */
	readonly systemTheme = $state({ isDark: false });

	private coarsePointer = new MediaQuery(MEDIA_QUERIES.COARSE_POINTER);

	private mobile = new MediaQuery(`max-width: ${DEFAULT_MOBILE_BREAKPOINT - 1}px`);

	private readonly subscribeWebView = createSubscriber((update) => {
		const observer = new MutationObserver(update);

		observer.observe(document.documentElement, { attributeFilter: [MOBILE_WEBVIEW_ATTRIBUTE] });

		return () => observer.disconnect();
	});

	/** Installed on a desktop, from Safari on macOS, a Chromium browser or any browser showing the
	 *  window controls overlay: the app runs in a window of its own, which holds the window buttons. */
	get isDesktopWebApp(): boolean {
		return (
			this.isWindowControlsOverlay ||
			(this.isStandalone && (this.isMacSafari || this.isDesktopChromium))
		);
	}

	get isMobile(): boolean {
		return this.mobile.current;
	}

	/** A mobile wrapper can opt in independently of the browser engine. */
	get isMobileWebView(): boolean {
		if (!browser || !this.isMobile) return false;

		this.subscribeWebView();

		return document.documentElement.hasAttribute(MOBILE_WEBVIEW_ATTRIBUTE);
	}

	/** A finger is the main pointer, so typing uses the on-screen keyboard. */
	get isTouch(): boolean {
		return this.coarsePointer.current;
	}

	get titlebarLayout(): TitlebarLayout {
		if (this.isMobile) return TitlebarLayout.NONE;

		if (this.isWindowControlsOverlay) {
			return this.isDesktopChromium ? TitlebarLayout.CHROME_OVERLAY : TitlebarLayout.NATIVE_OVERLAY;
		}

		return this.isDesktopWebApp && this.supportsWindowControlsOverlay
			? TitlebarLayout.BROWSER
			: TitlebarLayout.NONE;
	}

	constructor() {
		if (!browser) return;

		const ua = navigator.userAgent;
		const isTouch = navigator.maxTouchPoints > 0;

		this.isIOSDevice =
			UA_PATTERNS.IOS_PHONE.test(ua) || (UA_PATTERNS.MACINTOSH.test(ua) && isTouch);
		this.isApplePlatform = this.isIOSDevice || UA_PATTERNS.MACINTOSH.test(ua);
		// Safari keeps 'Safari/' in the UA; non-Safari iOS browsers emit their own
		// token instead. WKWebView typically omits 'Safari/' entirely.
		const hasSafariToken = UA_PATTERNS.SAFARI.test(ua) && !UA_PATTERNS.WEBVIEW_IOS.test(ua);

		this.isIOSSafari = this.isIOSDevice && hasSafariToken;
		this.isWKWebView = this.isIOSDevice && !hasSafariToken;
		this.isMacSafari =
			!this.isIOSDevice &&
			UA_PATTERNS.MACINTOSH.test(ua) &&
			hasSafariToken &&
			!UA_PATTERNS.NON_SAFARI_DESKTOP.test(ua);
		this.supportsWindowControlsOverlay = 'windowControlsOverlay' in navigator;
		// every WebKit page has webkit.messageHandlers, Safari's too; browsers on WebKit (Safari, iOS Chrome) also keep 'Safari/'
		this.isAppWindow =
			!!(window as Window & { webkit?: { messageHandlers?: unknown } }).webkit?.messageHandlers &&
			!UA_PATTERNS.SAFARI.test(ua);
		this.isDesktopChromium =
			!this.isIOSDevice && !UA_PATTERNS.ANDROID.test(ua) && UA_PATTERNS.CHROMIUM.test(ua);
		// navigator.standalone is the legacy iOS-only flag (deprecated but still
		// present); display-mode: standalone is the modern standard (Safari 16.4+).
		// A desktop install showing the window controls overlay matches its own display
		// mode instead of standalone, and switches between the two as the user toggles it.
		const isLegacyStandalone =
			(navigator as Navigator & { standalone?: boolean }).standalone === true;
		const standaloneMql = window.matchMedia(MEDIA_QUERIES.DISPLAY_MODE_STANDALONE);
		const overlayMql = window.matchMedia(MEDIA_QUERIES.DISPLAY_MODE_WINDOW_CONTROLS_OVERLAY);
		const installedMqls = [standaloneMql, overlayMql];
		const updateStandalone = () => {
			this.isWindowControlsOverlay = overlayMql.matches;
			this.isStandalone = isLegacyStandalone || installedMqls.some((mql) => mql.matches);
		};

		updateStandalone();
		this.systemTheme.isDark = window.matchMedia(MEDIA_QUERIES.PREFERS_DARK).matches;

		// isStandalone and systemTheme can change at runtime (e.g. user installs the
		// PWA while the tab is open); the UA-derived flags are static for the session
		for (const mql of installedMqls) mql.addEventListener('change', updateStandalone);

		const darkMql = window.matchMedia(MEDIA_QUERIES.PREFERS_DARK);

		darkMql.addEventListener('change', (e) => {
			this.systemTheme.isDark = e.matches;
		});
	}
}

export const deviceStore = new DeviceStore();
