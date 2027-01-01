import React, { Component, type ReactNode } from 'react'
import { View, Text, Pressable, StyleSheet } from 'react-native'
import { withTranslation, type WithTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'

interface Props extends WithTranslation {
  children: ReactNode
  colors: typeof Colors.light
}

interface State {
  hasError: boolean
}

class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false }

  static getDerivedStateFromError(): State {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('ErrorBoundary caught an error:', error, info)
  }

  render() {
    if (!this.state.hasError) return this.props.children
    return <ErrorFallback t={this.props.t} colors={this.props.colors} onRetry={() => this.setState({ hasError: false })} />
  }
}

function ErrorFallback({ t, colors, onRetry }: { t: Props['t']; colors: Props['colors']; onRetry: () => void }) {
  return (
    <View style={[styles.container, { backgroundColor: colors.background }]}>
      <Text style={[styles.title, { color: colors.text }]}>{t('errors.unexpected.title')}</Text>
      <Text style={[styles.message, { color: colors.textSecondary }]}>{t('errors.unexpected.message')}</Text>
      <Pressable
        style={[styles.button, { backgroundColor: colors.primary }]}
        onPress={onRetry}
        accessibilityRole="button"
        accessibilityLabel={t('errors.unexpected.retry')}
      >
        <Text style={styles.buttonText}>{t('errors.unexpected.retry')}</Text>
      </Pressable>
    </View>
  )
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  title: {
    fontSize: 20,
    fontWeight: 'bold',
    marginBottom: 10,
  },
  message: {
    fontSize: 14,
    textAlign: 'center',
    marginBottom: 20,
  },
  button: {
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 8,
  },
  buttonText: {
    color: '#fff',
    fontWeight: '600',
  },
})

const TranslatedErrorBoundary = withTranslation()(ErrorBoundary)

export default function ThemedErrorBoundary({ children }: { children: ReactNode }) {
  const colors = Colors[useColorScheme() ?? 'light']
  return <TranslatedErrorBoundary colors={colors}>{children}</TranslatedErrorBoundary>
}
