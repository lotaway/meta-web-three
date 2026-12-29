import React from 'react';
import { View, Text, TouchableOpacity, StyleSheet, type StyleProp, type TextStyle } from 'react-native';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { Colors } from '@/constants/Colors';

type AppColors = typeof Colors.light;

interface ProductInfoRowProps {
  title: string;
  content: string;
  showArrow?: boolean;
  colors: AppColors;
  contentStyle?: StyleProp<TextStyle>;
  onPress?: () => void;
}

export function ProductInfoRow({ title, content, showArrow, colors, contentStyle, onPress }: ProductInfoRowProps) {
  const rowContent = (
    <>
      <Text style={[styles.rowTitle, { color: colors.fontColorLight }]}>{title}</Text>
      <Text numberOfLines={1} style={[styles.rowContent, { color: colors.fontColorDark }, contentStyle]}>
        {content}
      </Text>
      {showArrow && onPress && <IconSymbol name="chevron.right" size={14} color={colors.fontColorLight} />}
    </>
  )

  if (!onPress) return <View style={styles.infoRow}>{rowContent}</View>

  return (
    <TouchableOpacity style={styles.infoRow} onPress={onPress} accessibilityRole="button" accessibilityLabel={`${title}: ${content}`}>
      {rowContent}
    </TouchableOpacity>
  )
}

const styles = StyleSheet.create({
  infoRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 15,
    borderBottomWidth: 1,
    borderBottomColor: '#f9f9f9',
  },
  rowTitle: {
    width: 80,
    fontSize: 14,
  },
  rowContent: {
    flex: 1,
    fontSize: 14,
  },
});
