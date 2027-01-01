import React, { type ReactNode } from 'react'
import { StripeProvider } from '@stripe/stripe-react-native'
import { STRIPE_PUBLISHABLE_KEY } from '@/api/generated'

export function StripePaymentProvider({ children }: { children: ReactNode }) {
  if (!STRIPE_PUBLISHABLE_KEY) return <>{children}</>
  return (
    <StripeProvider publishableKey={STRIPE_PUBLISHABLE_KEY}>
      {children}
    </StripeProvider>
  )
}
