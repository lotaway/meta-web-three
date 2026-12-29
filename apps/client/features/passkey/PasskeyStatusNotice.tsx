import { Text, TouchableOpacity, View } from 'react-native'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { passkeyStyles } from '@/features/passkey/passkey.styles'
import type { PasskeyStatus } from '@/features/passkey/passkey.types'

type PasskeyStatusNoticeProps = {
  status: PasskeyStatus
  token: string | null
  errorMessage: string | null
  onReset: () => void
}

export function PasskeyStatusNotice({
  status,
  token,
  errorMessage,
  onReset,
}: PasskeyStatusNoticeProps) {
  const { t } = useTranslation()
  const colors = Colors[useColorScheme() ?? 'light']
  if (status === 'success') {
    return (
      <View style={[passkeyStyles.statusBox, { backgroundColor: colors.card, borderWidth: 1, borderColor: colors.border }]}>
        <IconSymbol name="checkmark.circle.fill" size={16} color="#279b55" />
        <Text style={[passkeyStyles.statusText, { color: colors.text }]}>
          {token ? t('passkey.login_success') : t('passkey.register_success')}
        </Text>
      </View>
    )
  }

  if (status !== 'error' || !errorMessage) {
    return null
  }

  return (
    <View style={[passkeyStyles.statusBox, { backgroundColor: colors.card, borderWidth: 1, borderColor: colors.border }]}>
      <IconSymbol name="exclamationmark.triangle.fill" size={16} color="#dd524d" />
      <Text style={[passkeyStyles.statusText, { color: colors.text }]}>{errorMessage}</Text>
      <TouchableOpacity onPress={onReset} style={passkeyStyles.retryButton} accessibilityRole="button" accessibilityLabel={t('passkey.retry_button')}>
        <Text style={passkeyStyles.retryText}>{t('passkey.retry_button')}</Text>
      </TouchableOpacity>
    </View>
  )
}
