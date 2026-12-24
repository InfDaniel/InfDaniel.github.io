import { siteConfig } from "@/config";
import type { Locale, LocalizedString } from "@/types/config";

export const LOCALES: readonly Locale[] = ["en", "zh"];
export const DEFAULT_LOCALE: Locale = "en";

const OTHER_LOCALE: Record<Locale, Locale> = {
	en: "zh",
	zh: "en",
};

export function isLocale(value: string | null | undefined): value is Locale {
	return value === "en" || value === "zh";
}

export function getOtherLocale(locale: Locale): Locale {
	return OTHER_LOCALE[locale];
}

/**
 * Maps a route locale to the key used by the i18n language dictionaries.
 */
export function getLangCode(locale: Locale): "en" | "zh_CN" {
	return locale === "zh" ? "zh_CN" : "en";
}

/**
 * Maps a route locale to the value used for the `lang` HTML attribute.
 */
export function getHtmlLang(locale: Locale): string {
	return locale === "zh" ? "zh-CN" : "en";
}

export function getLocaleLabel(locale: Locale): string {
	return locale === "zh" ? "中文" : "English";
}

export function getDefaultLocale(): Locale {
	return isLocale(siteConfig.lang) ? siteConfig.lang : DEFAULT_LOCALE;
}

/**
 * Extracts the locale from a pathname like `/en/posts/hello-world/`.
 * Falls back to the default locale when no locale segment is present.
 */
export function getLocaleFromPath(pathname: string): Locale {
	const segments = pathname.split("/").filter(Boolean);
	for (const segment of segments.slice(0, 2)) {
		if (isLocale(segment)) {
			return segment;
		}
	}
	return getDefaultLocale();
}

export function getLocaleFromUrl(url: URL): Locale {
	return getLocaleFromPath(url.pathname);
}

export function resolveLocalized(
	value: LocalizedString | undefined,
	locale: Locale,
): string {
	if (!value) {
		return "";
	}
	if (typeof value === "string") {
		return value;
	}
	return value[locale] ?? value.en ?? value.zh ?? "";
}
