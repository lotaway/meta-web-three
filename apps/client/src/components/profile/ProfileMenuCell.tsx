import React from 'react'
import { View, Text, StyleSheet, TouchableOpacity } from 'react-native'
import { IconSymbol, type IconSymbolName } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'

type ProfileMenuCellProps = {
  icon: IconSymbolName
  title: string
  color: string
  onPress?: () => void
  showBorder?: boolean
  badge?: number | null
  badgeAccessibilityLabel?: string
}

type ProfileMenuColors = typeof Colors.light

type ProfileMenuContentProps = Pick<ProfileMenuCellProps, 'icon' | 'title' | 'color' | 'badge' | 'onPress'> & {
  colors: ProfileMenuColors
}

function ProfileMenuContent({ icon, title, color, badge, onPress, colors }: ProfileMenuContentProps) {
  return (
    <>
      <View style={styles.menuLeft}>
        <IconSymbol name={icon} size={20} color={color} />
        <Text style={[styles.menuTitle, { color: colors.fontColorDark }]}>{title}</Text>
        {badge != null && badge > 0 && (
          <View style={styles.badge}>
            <Text style={styles.badgeText}>{badge > 99 ? '99+' : badge}</Text>
          </View>
        )}
      </View>
      {onPress && <IconSymbol name="chevron.right" size={16} color={colors.fontColorLight} />}
    </>
  )
}

function ProfileMenuStatic({ icon, title, color, showBorder = true, badge, colors }: ProfileMenuCellProps & { colors: ProfileMenuColors }) {
  return (
    <View style={[styles.menuCell, showBorder && styles.bottomBorder, { borderBottomColor: colors.border }]}>
      <ProfileMenuContent icon={icon} title={title} color={color} badge={badge} colors={colors} />
    </View>
  )
}

function ProfileMenuAction({ icon, title, color, showBorder = true, badge, badgeAccessibilityLabel, onPress, colors }: ProfileMenuCellProps & { onPress: () => void; colors: ProfileMenuColors }) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={badgeAccessibilityLabel ?? title}
      style={[styles.menuCell, showBorder && styles.bottomBorder, { borderBottomColor: colors.border }]}
      onPress={onPress}
    >
      <ProfileMenuContent icon={icon} title={title} color={color} badge={badge} onPress={onPress} colors={colors} />
    </TouchableOpacity>
  )
}

export default function ProfileMenuCell(props: ProfileMenuCellProps) {
  const colors = Colors[useColorScheme() ?? 'light']
  if (!props.onPress) return <ProfileMenuStatic {...props} colors={colors} />
  return <ProfileMenuAction {...props} onPress={props.onPress} colors={colors} />
}

const styles = StyleSheet.create({
  menuCell: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 15,
    paddingHorizontal: 15,
  },
  bottomBorder: {
    borderBottomWidth: 1,
    borderBottomColor: '#f0f0f0',
  },
  menuLeft: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  menuTitle: {
    fontSize: 15,
    marginLeft: 15,
  },
  badge: {
    backgroundColor: '#FF3B30',
    borderRadius: 10,
    minWidth: 20,
    height: 20,
    justifyContent: 'center',
    alignItems: 'center',
    marginLeft: 8,
    paddingHorizontal: 6,
  },
  badgeText: {
    color: '#fff',
    fontSize: 11,
    fontWeight: '600',
  },
})
