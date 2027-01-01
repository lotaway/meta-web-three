import { ActivityIndicator, Text, TouchableOpacity } from 'react-native'
import type { ComponentProps } from 'react'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { passkeyStyles } from '@/features/passkey/passkey.styles'
import type { PasskeyStatus } from '@/features/passkey/passkey.types'

type IconName = ComponentProps<typeof IconSymbol>['name']

type PasskeyActionButtonProps = {
  label: string
  onPress: () => void
  status: PasskeyStatus
  idleIconName: IconName
  successLabel?: string
  errorLabel?: string
  idleBackgroundColor: string
}

function getButtonStyle(
  status: PasskeyStatus,
  idleBackgroundColor: string,
) {
  if (status === 'success') {
    return { backgroundColor: '#4cd964' }
  }

  if (status === 'error') {
    return { backgroundColor: '#dd524d' }
  }

  if (status === 'loading') {
    return [passkeyStyles.buttonDisabled, { backgroundColor: idleBackgroundColor }]
  }

  return { backgroundColor: idleBackgroundColor }
}

function getButtonAppearance(status: PasskeyStatus, label: string, idleIconName: IconName, successLabel: string, errorLabel: string): { icon: IconName; text: string } {
  if (status === 'success') return { icon: 'checkmark.shield.fill', text: successLabel }
  if (status === 'error') return { icon: 'exclamationmark.triangle.fill', text: errorLabel }
  return { icon: idleIconName, text: label }
}

function getButtonContent(status: PasskeyStatus, label: string, idleIconName: IconName, successLabel: string, errorLabel: string) {
  if (status === 'loading') return <ActivityIndicator color="#fff" size="small" />
  const appearance = getButtonAppearance(status, label, idleIconName, successLabel, errorLabel)
  return (
    <>
      <IconSymbol name={appearance.icon} size={18} color="#fff" />
      <Text style={passkeyStyles.buttonText}>{appearance.text}</Text>
    </>
  )
}

function resolveAccessibilityLabel(status: PasskeyStatus, label: string, successLabel: string, errorLabel: string) {
  if (status === 'success') return successLabel
  if (status === 'error') return errorLabel
  return label
}

export function PasskeyActionButton({ label, onPress, status, idleIconName, successLabel = label, errorLabel = label, idleBackgroundColor }: PasskeyActionButtonProps) {
  return (
    <TouchableOpacity style={[passkeyStyles.button, getButtonStyle(status, idleBackgroundColor)]} onPress={onPress} disabled={status === 'loading'} accessibilityRole="button" accessibilityLabel={resolveAccessibilityLabel(status, label, successLabel, errorLabel)} accessibilityState={{ disabled: status === 'loading', busy: status === 'loading' }} activeOpacity={0.82}>
      {getButtonContent(status, label, idleIconName, successLabel, errorLabel)}
    </TouchableOpacity>
  )
}
