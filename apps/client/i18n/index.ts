import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import * as Localization from 'expo-localization';
import AsyncStorage from '@react-native-async-storage/async-storage';

import en from './locales/en.json';
import zh from './locales/zh.json';

const resources = {
  en: { translation: en },
  zh: { translation: zh },
};

function getDefaultLanguage() {
  try {
    return Localization.getLocales()[0]?.languageCode || 'zh';
  } catch {
    return 'zh';
  }
}

function initI18nInstance() {
  i18n.use(initReactI18next).init({
    resources,
    lng: getDefaultLanguage(),
    fallbackLng: 'zh',
    interpolation: { escapeValue: false },
  });
}

async function readSavedLanguage() {
  if (typeof window === 'undefined') return null;
  try {
    return await AsyncStorage.getItem('user-language');
  } catch {
    return null;
  }
}

const initI18n = async () => {
  initI18nInstance();
  const savedLanguage = await readSavedLanguage();
  if (savedLanguage && savedLanguage !== i18n.language) await i18n.changeLanguage(savedLanguage);
};

initI18n();

export default i18n;
