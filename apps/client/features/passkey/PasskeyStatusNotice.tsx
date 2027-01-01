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

type Translate = ReturnType<typeof useTranslation>['t']
type NoticeColors = typeof Colors.light
type NoticeContentProps = { t: Translate; colors: NoticeColors }

function PasskeySuccessNotice({ token, t, colors }: NoticeContentProps & { token: string | null }) {
  return (
    <View style={[passkeyStyles.statusBox, { backgroundColor: colors.card, borderWidth: 1, borderColor: colors.border }]}>
      <IconSymbol name="checkmark.circle.fill" size={16} color="#279b55" />
      <Text style={[passkeyStyles.statusText, { color: colors.text }]}>{token ? t('passkey.login_success') : t('passkey.register_success')}</Text>
    </View>
  )
}

function PasskeyErrorNotice({ errorMessage, onReset, t, colors }: NoticeContentProps & { errorMessage: string; onReset: () => void }) {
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

export function PasskeyStatusNotice({ status, token, errorMessage, onReset }: PasskeyStatusNoticeProps) {
  const { t } = useTranslation()
  const colors = Colors[useColorScheme() ?? 'light']
  if (status === 'success') return <PasskeySuccessNotice token={token} t={t} colors={colors} />
  if (status !== 'error' || !errorMessage) return null
  return <PasskeyErrorNotice errorMessage={errorMessage} onReset={onReset} t={t} colors={colors} />
}
