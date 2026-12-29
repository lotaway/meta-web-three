import React from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  Image,
  TouchableOpacity,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { router } from 'expo-router';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { CategoryContainer, type CategoryContainerState, type CategoryVM } from '@/containers/category/CategoryContainer';

type AppColors = typeof Colors.light;

function navigateToProductList(subCategoryId: number, subCategoryName: string) {
  router.push({
    pathname: '/category/[id]',
    params: { id: subCategoryId, name: subCategoryName },
  });
}

function PrimaryCategoryItem({ category, selectedId, colors, onSelect }: {
  category: CategoryVM; selectedId: number | null; colors: AppColors; onSelect: (id: number) => void
}) {
  const selected = selectedId === category.id;
  return (
    <TouchableOpacity
      key={category.id}
      style={[styles.fItem, selected && { backgroundColor: colors.background }]}
      onPress={() => onSelect(category.id)}
      accessibilityRole="button"
      accessibilityLabel={category.name}
      accessibilityState={{ selected }}
    >
      {selected && <View style={[styles.activeLine, { backgroundColor: colors.primary }]} />}
      <Text style={[styles.fItemText, { color: selected ? colors.primary : colors.fontColorBase }]}>
        {category.name}
      </Text>
    </TouchableOpacity>
  );
}

function SecondaryCategoryItem({ subCategory, colors, itemWidth, imageSize }: { subCategory: CategoryVM; colors: AppColors; itemWidth: `${number}%`; imageSize: number }) {
  return (
    <TouchableOpacity
      key={subCategory.id}
      style={[styles.sItem, { width: itemWidth }]}
      onPress={() => navigateToProductList(subCategory.id, subCategory.name)}
      accessibilityRole="button"
      accessibilityLabel={subCategory.name}
    >
      <Image accessible={false} source={{ uri: subCategory.icon || 'https://via.placeholder.com/70' }} style={[styles.sImage, { width: imageSize, height: imageSize }]} />
      <Text style={[styles.sItemText, { color: colors.fontColorBase }]}>{subCategory.name}</Text>
    </TouchableOpacity>
  );
}

function PrimaryCategoryList({ primaryCategories, selectedMainCategoryId, colors, onMainCategorySelect }: {
  primaryCategories: CategoryVM[]; selectedMainCategoryId: number | null; colors: AppColors; onMainCategorySelect: (id: number) => void
}) {
  return (
    <ScrollView style={[styles.leftAside, { backgroundColor: colors.card }]} showsVerticalScrollIndicator={false}>
      {primaryCategories.map((category) => (
        <PrimaryCategoryItem key={category.id} category={category} selectedId={selectedMainCategoryId} colors={colors} onSelect={onMainCategorySelect} />
      ))}
    </ScrollView>
  );
}

function SecondaryCategoryList({ secondaryCategories, colors, screenWidth }: { secondaryCategories: CategoryVM[]; colors: AppColors; screenWidth: number }) {
  const columns = screenWidth < 360 ? 2 : screenWidth < 600 ? 3 : 4
  const itemWidth = `${100 / columns}%` as `${number}%`
  const imageSize = Math.min(70, Math.max(40, Math.floor((screenWidth - 100) / columns - 16)))
  return (
    <ScrollView style={styles.rightAside} showsVerticalScrollIndicator={false}>
      <View style={[styles.sList, { backgroundColor: colors.card }]}>
        {secondaryCategories.map((subCategory) => (
          <SecondaryCategoryItem key={subCategory.id} subCategory={subCategory} colors={colors} itemWidth={itemWidth} imageSize={imageSize} />
        ))}
      </View>
    </ScrollView>
  );
}

function CategoryContent({ data, colors }: { data: CategoryContainerState; colors: AppColors }) {
  const { width } = useWindowDimensions()
  const { primaryCategories, secondaryCategories, selectedMainCategoryId, onMainCategorySelect } = data;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <View style={styles.content}>
        <PrimaryCategoryList primaryCategories={primaryCategories} selectedMainCategoryId={selectedMainCategoryId} colors={colors} onMainCategorySelect={onMainCategorySelect} />
        <SecondaryCategoryList secondaryCategories={secondaryCategories} colors={colors} screenWidth={width} />
      </View>
    </SafeAreaView>
  );
}

export default function CategoryScreen() {
  const colorScheme = useColorScheme() ?? 'light';
  const colors = Colors[colorScheme];
  return (
    <CategoryContainer>
      {(data) => <CategoryContent data={data} colors={colors} />}
    </CategoryContainer>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  content: {
    flex: 1,
    flexDirection: 'row',
  },
  leftAside: {
    width: 100,
  },
  fItem: {
    width: '100%',
    height: 50,
    justifyContent: 'center',
    alignItems: 'center',
    position: 'relative',
  },
  activeLine: {
    position: 'absolute',
    left: 0,
    top: '30%',
    height: '40%',
    width: 4,
    borderRadius: 2,
  },
  fItemText: {
    fontSize: 14,
  },
  rightAside: {
    flex: 1,
    paddingLeft: 10,
  },
  sList: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    marginTop: 10,
    paddingVertical: 10,
    borderRadius: 8,
  },
  sItem: {
    width: '33.33%',
    alignItems: 'center',
    paddingBottom: 20,
  },
  sImage: {
    width: 70,
    height: 70,
    marginBottom: 8,
  },
  sItemText: {
    fontSize: 12,
  },
});
