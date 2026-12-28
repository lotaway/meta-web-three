import { useEffect } from 'react'
import { useTranslation } from 'react-i18next'
import { Text, View } from 'react-native'
import { PasskeyActionButton } from '@/features/passkey/PasskeyActionButton'
import { passkeyStyles } from '@/features/passkey/passkey.styles'
import { usePasskey } from '@/hooks/usePasskey'
import type { PasskeyStatus } from '@/features/passkey/passkey.types'
import { FEATURE_PASSKEY_ENABLED } from '@/constants/Features'

type Props = {
  label?: string
  onAuthorized?: (token: string | null) => void
  onError?: (message: string) => void
}

function applyPasskeyStateChange(
  status: PasskeyStatus,
  token: string | null,
  errorMessage: string | null,
  onAuthorized: ((token: string | null) => void) | undefined,
  onError: ((message: string) => void) | undefined,
  reset: () => void,
) {
  if (status === 'success') onAuthorized?.(token)

  if (status === 'error' && errorMessage) onError?.(errorMessage)

  if (status === 'success' || status === 'error') {
    const timer = setTimeout(reset, 2500)
    return () => clearTimeout(timer)
  }
}

function PasskeyBetaAction({ label, status, onPress }: {
  label: string
  status: PasskeyStatus
  onPress: () => void
}) {
  const { t } = useTranslation()
  return (
    <PasskeyActionButton
      label={label}
      onPress={onPress}
      status={status}
      idleIconName="faceid"
      successLabel={t('passkey.beta_success_label')}
      errorLabel={t('passkey.beta_retry_label')}
      idleBackgroundColor="#fa436a"
    />
  )
}

export default function PasskeyAuthBeta({
  label,
  onAuthorized,
  onError,
}: Props) {
  const { t } = useTranslation()
  const { status, errorMessage, token, loginWithPasskey, reset } = usePasskey()

  useEffect(() => {
    return applyPasskeyStateChange(status, token, errorMessage, onAuthorized, onError, reset)
  }, [errorMessage, onAuthorized, onError, reset, status, token])

  if (!FEATURE_PASSKEY_ENABLED) {
    return null
  }

  return (
    <View>
      <PasskeyBetaAction label={label ?? t('passkey.beta_default_label')} status={status} onPress={loginWithPasskey} />
      {status === 'error' && errorMessage ? (
        <Text style={passkeyStyles.errorHint}>{errorMessage}</Text>
      ) : null}
    </View>
  )
}
