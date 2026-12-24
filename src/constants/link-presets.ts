import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import { LinkPreset, type Locale, type NavBarLink } from "@/types/config";

export function getLinkPreset(
	preset: LinkPreset,
	locale: Locale,
): NavBarLink {
	switch (preset) {
		case LinkPreset.Home:
			return {
				name: i18n(I18nKey.home, locale),
				url: `/${locale}/`,
			};
		case LinkPreset.About:
			return {
				name: i18n(I18nKey.about, locale),
				url: `/${locale}/about/`,
			};
		case LinkPreset.Archive:
			return {
				name: i18n(I18nKey.archive, locale),
				url: `/${locale}/archive/`,
			};
		default:
			throw new Error(`Unknown link preset: ${preset}`);
	}
}
