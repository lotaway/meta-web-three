import { DarkTheme, DefaultTheme, ThemeProvider } from '@react-navigation/native';
import { useFonts } from 'expo-font';
import { Stack } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import 'react-native-reanimated';
import './../i18n';

import { useColorScheme } from '../hooks/useColorScheme';
import { AuthProvider } from '@/contexts/AuthContext';
import { initializeApiInterceptors } from '@/lib/api';
import ErrorBoundary from '../components/ErrorBoundary';
import { StripePaymentProvider } from '../components/StripePaymentProvider';

function NavigationStack() {
  return (
    <>
      <Stack>
        <Stack.Screen name="(tabs)" options={{ headerShown: false }} />
        <Stack.Screen name="+not-found" />
      </Stack>
      <StatusBar style="auto" />
    </>
  );
}

initializeApiInterceptors();

export default function RootLayout() {
  const colorScheme = useColorScheme();
  const [loaded] = useFonts({ SpaceMono: require('../assets/fonts/SpaceMono-Regular.ttf') });

  if (!loaded) return null;

  return (
    <ErrorBoundary>
      <AuthProvider>
        <StripePaymentProvider>
          <ThemeProvider value={colorScheme === 'dark' ? DarkTheme : DefaultTheme}>
            <NavigationStack />
          </ThemeProvider>
        </StripePaymentProvider>
      </AuthProvider>
    </ErrorBoundary>
  );
}
