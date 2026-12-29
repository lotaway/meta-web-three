import React, { useState, useCallback, useRef } from 'react'
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  FlatList,
  Image,
  ActivityIndicator,
  Keyboard,
  Alert,
} from 'react-native'
import { useRouter, useLocalSearchParams } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import AsyncStorage from '@react-native-async-storage/async-storage'
import { useFocusEffect } from '@react-navigation/native'
import * as ImagePicker from 'expo-image-picker'
import { Colors } from '@/constants/Colors'
import { styles } from './search.styles'
import { HOT_SEARCHES } from '@/constants/search'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { productApi } from '@/api/generated'
import type { ProductDTO } from '@/src/generated/api/models'
import { withRequiredIds, type WithRequiredId } from '@/adapters/requiredId'
import {
  aiShoppingApi,
  type AiProductMatch,
  type TextCorrection,
} from '@/lib/api/aiShopping'

const SEARCH_HISTORY_KEY = '@meta_web_three:search_history'
const MAX_HISTORY = 10

function getRouteString(value: string | string[] | undefined): string {
  const first = Array.isArray(value) ? value[0] : value
  return typeof first === 'string' ? first : ''
}



type AppColors = typeof Colors.light
type AppRouter = ReturnType<typeof useRouter>
type Translate = ReturnType<typeof useTranslation>['t']
type SetStringArray = React.Dispatch<React.SetStateAction<string[]>>
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type ProductDTOWithId = WithRequiredId<ProductDTO>
type SetSearchResults = React.Dispatch<React.SetStateAction<ProductDTOWithId[]>>
type SetAiMatches = React.Dispatch<React.SetStateAction<AiProductMatch[]>>
type SetCorrection = React.Dispatch<React.SetStateAction<TextCorrection | null>>
type SearchError = 'keyword' | 'image' | null
type ProductSearchResult = PromiseSettledResult<Awaited<ReturnType<typeof productApi.listProducts>>>
type AiSearchResult = PromiseSettledResult<Awaited<ReturnType<typeof aiShoppingApi.search>>>

function buildSearchHistory(newKeyword: string, history: string[]) {
  return [newKeyword, ...history.filter(k => k !== newKeyword)].slice(0, MAX_HISTORY)
}

async function writeSearchHistory(history: string[], t: Translate) {
  try {
    await AsyncStorage.setItem(SEARCH_HISTORY_KEY, JSON.stringify(history))
  } catch (error: unknown) {
    console.error('Save search history failed:', error)
    Alert.alert(t('common.error'), t('search.history_save_failed'))
  }
}

async function loadSearchHistoryData(setHistory: SetStringArray) {
  try {
    const history = await AsyncStorage.getItem(SEARCH_HISTORY_KEY)
    if (history) {
      const parsed: unknown = JSON.parse(history)
      setHistory(Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === 'string').slice(0, MAX_HISTORY) : [])
    }
  } catch (error: unknown) {
    console.error('Load search history failed:', error)
    setHistory([])
  }
}

async function clearSearchHistoryData(setHistory: SetStringArray, t: Translate) {
  setHistory([])
  try {
    await AsyncStorage.removeItem(SEARCH_HISTORY_KEY)
  } catch (error: unknown) {
    console.error('Clear search history failed:', error)
    Alert.alert(t('common.error'), t('search.history_clear_failed'))
  }
}

function applyProductResult(result: ProductSearchResult, setResults: SetSearchResults, setSearchError: React.Dispatch<React.SetStateAction<SearchError>>) {
  if (result.status === 'fulfilled' && Array.isArray(result.value.data)) {
    setResults(withRequiredIds(result.value.data))
    setSearchError(null)
    return
  }
  console.error('Search failed:', result)
  setResults([])
  setSearchError('keyword')
}

function applyAiResult(result: AiSearchResult, matches: SetAiMatches, correction: SetCorrection, enabled: SetBoolean) {
  if (result.status !== 'fulfilled') {
    console.error('AI search failed:', result)
    enabled(false)
    return
  }
  matches(result.value.matches || [])
  correction(result.value.correction || null)
  enabled(true)
}

async function runKeywordSearch(keyword: string, state: SearchState, requestId: number) {
  const [productResult, aiResult] = await Promise.allSettled([
    productApi.listProducts({ keyword }),
    aiShoppingApi.search(keyword, 10),
  ])
  if (requestId !== state.searchRequestIdRef.current) return
  applyProductResult(productResult, state.setSearchResults, state.setSearchError)
  applyAiResult(aiResult, state.setAiMatches, state.setCorrection, state.setAiEnabled)
}

async function runImageSearch(uri: string, state: SearchState, requestId: number) {
  try {
    const response = await fetch(uri)
    if (!response.ok) throw new Error(`Image request failed with status ${response.status}`)
    const blob = await response.blob()
    const matches = await aiShoppingApi.imageSearch(blob, 10)
    if (requestId !== state.searchRequestIdRef.current) return
    state.setAiMatches(matches || [])
    state.setAiEnabled(true)
  } catch (error: unknown) {
    console.error('Image search failed:', error)
    if (requestId === state.searchRequestIdRef.current) {
      state.setAiEnabled(false)
      state.setSearchError('image')
    }
  } finally {
    if (requestId === state.searchRequestIdRef.current) state.setIsImageSearching(false)
  }
}

async function saveSearchKeyword(keyword: string, state: SearchState, t: Translate) {
  if (!keyword.trim()) return
  const updated = buildSearchHistory(keyword, state.searchHistory)
  state.setSearchHistory(updated)
  await writeSearchHistory(updated, t)
}

async function runKeywordSearchFlow(keywordInput: string | undefined, state: SearchState, t: Translate) {
  const keyword = (keywordInput || state.keyword).trim()
  if (!keyword) return
  const requestId = ++state.searchRequestIdRef.current
  state.setIsImageSearching(false)
  state.setSearchError(null)
  Keyboard.dismiss()
  state.setKeyword(keyword)
  state.setIsSearching(true)
  state.setHasSearched(true)
  state.setAiMatches([])
  state.setCorrection(null)
  await saveSearchKeyword(keyword, state, t)
  if (requestId !== state.searchRequestIdRef.current) return
  await runKeywordSearch(keyword, state, requestId)
  if (requestId === state.searchRequestIdRef.current) state.setIsSearching(false)
}

function prepareImageSearch(state: SearchState) {
  state.setIsSearching(false)
  state.setSearchError(null)
  Keyboard.dismiss()
  state.setHasSearched(true)
  state.setIsImageSearching(true)
  state.setAiMatches([])
  state.setCorrection(null)
  state.setSearchResults([])
}

async function runImageSearchFlow(state: SearchState, t: Translate) {
  const requestId = ++state.searchRequestIdRef.current
  state.setIsSearching(false)
  state.setIsImageSearching(false)
  try {
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync()
    if (!permission.granted) {
      if (requestId === state.searchRequestIdRef.current) {
        Alert.alert(t('common.error'), t('search.image_permission_denied'))
      }
      return
    }
    if (requestId !== state.searchRequestIdRef.current) return
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsEditing: true,
      aspect: [1, 1],
      quality: 0.7,
    })
    if (requestId !== state.searchRequestIdRef.current || result.canceled || !result.assets?.[0]) return
    prepareImageSearch(state)
    await runImageSearch(result.assets[0].uri, state, requestId)
  } catch (error: unknown) {
    if (requestId !== state.searchRequestIdRef.current) return
    console.error('Unable to start image search:', error)
    Alert.alert(t('common.error'), t('search.image_search_failed'))
  }
}

function useSearchState() {
  const params = useLocalSearchParams()
  const [keyword, setKeyword] = useState(getRouteString(params.keyword))
  const [searchHistory, setSearchHistory] = useState<string[]>([])
  const [searchResults, setSearchResults] = useState<ProductDTOWithId[]>([])
  const [isSearching, setIsSearching] = useState(false)
  const [hasSearched, setHasSearched] = useState(false)
  const [aiMatches, setAiMatches] = useState<AiProductMatch[]>([])
  const [correction, setCorrection] = useState<TextCorrection | null>(null)
  const [aiEnabled, setAiEnabled] = useState(true)
  const [isImageSearching, setIsImageSearching] = useState(false)
  const [searchError, setSearchError] = useState<SearchError>(null)
  const inputRef = useRef<TextInput>(null)
  const searchRequestIdRef = useRef(0)
  return { keyword, setKeyword, searchHistory, setSearchHistory, searchResults, setSearchResults, isSearching, setIsSearching, hasSearched, setHasSearched, aiMatches, setAiMatches, correction, setCorrection, aiEnabled, setAiEnabled, isImageSearching, setIsImageSearching, inputRef, searchRequestIdRef, searchError, setSearchError }
}

type SearchState = ReturnType<typeof useSearchState>

function createSearchActions(state: SearchState, router: AppRouter, t: Translate) {
  return {
    handleSearch: (keyword?: string) => runKeywordSearchFlow(keyword, state, t),
    handleImageSearch: () => runImageSearchFlow(state, t),
    handleProductPress: (productId: number) => router.push({ pathname: '/product/[id]', params: { id: productId } }),
    clearHistory: () => clearSearchHistoryData(state.setSearchHistory, t),
  }
}

type SearchActions = ReturnType<typeof createSearchActions>

function useSearchController() {
  const { t } = useTranslation()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const state = useSearchState()
  useFocusEffect(
    useCallback(() => {
      loadSearchHistoryData(state.setSearchHistory)
      state.inputRef.current?.focus()
    }, [])
  )
  React.useEffect(() => () => {
    state.searchRequestIdRef.current += 1
  }, [state.searchRequestIdRef])
  return { t, router, colors, ...state, ...createSearchActions(state, router, t) }
}

interface SearchViewProps extends SearchState, SearchActions {
  t: Translate
  colors: AppColors
  router: AppRouter
}

function ClearKeywordButton({ keyword, colors, setKeyword, t }: Pick<SearchViewProps, 'keyword' | 'colors' | 'setKeyword' | 't'>) {
  if (!keyword) return null
  return (
    <TouchableOpacity onPress={() => setKeyword('')} accessibilityRole="button" accessibilityLabel={t('search.clear_keyword')}>
      <IconSymbol name="xmark.circle.fill" size={20} color={colors.textSecondary} />
    </TouchableOpacity>
  )
}

function SearchInputBar({ colors, keyword, inputRef, setKeyword, handleSearch, t }: SearchViewProps) {
  return (
    <View style={[styles.searchBar, { backgroundColor: colors.card, borderColor: colors.border }]}>
      <IconSymbol name="magnifyingglass" size={20} color={colors.textSecondary} />
      <TextInput
        ref={inputRef} style={[styles.searchInput, { color: colors.text }]}
        placeholder={t('common.search_placeholder')} placeholderTextColor={colors.textSecondary}
        value={keyword} onChangeText={setKeyword} onSubmitEditing={() => handleSearch()}
        returnKeyType="search" autoCapitalize="none" accessibilityLabel={t('common.search_placeholder')}
      />
      <ClearKeywordButton keyword={keyword} colors={colors} setKeyword={setKeyword} />
    </View>
  )
}

function SearchHeader(props: SearchViewProps) {
  const { colors, router, isImageSearching, handleImageSearch, handleSearch, t } = props
  return (
    <View style={[styles.header, { backgroundColor: colors.background }]}>
      <TouchableOpacity style={styles.backBtn} onPress={() => router.back()} accessibilityRole="button" accessibilityLabel={t('search.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <SearchInputBar {...props} />
      <TouchableOpacity style={styles.imageBtn} onPress={handleImageSearch} disabled={isImageSearching} accessibilityRole="button" accessibilityLabel={t('search.image_search')} accessibilityState={{ disabled: isImageSearching }}>
        <IconSymbol name="photo" size={22} color={colors.text} />
      </TouchableOpacity>
      <TouchableOpacity style={styles.searchBtn} onPress={() => handleSearch()} accessibilityRole="button" accessibilityLabel={t('search.btn')}>
        <Text style={styles.searchBtnText}>{t('search.btn')}</Text>
      </TouchableOpacity>
    </View>
  )
}

function CorrectionBanner({ correction, keyword, colors, handleSearch, t }: SearchViewProps) {
  if (!correction || !correction.changed || !correction.corrected) return null
  const next = correction.corrected === keyword ? keyword : correction.corrected
  return (
    <View style={[styles.correctionBanner, { backgroundColor: colors.tint }]}>
      <IconSymbol name="wand.and.stars" size={16} color="#fff" />
      <Text style={styles.correctionText}>
        {t('search.correction_prefix')}
        <Text style={styles.correctionStrong}>{correction.corrected}</Text>
      </Text>
      <TouchableOpacity onPress={() => handleSearch(next)} accessibilityRole="button" accessibilityLabel={t('search.correction_apply')}>
        <Text style={styles.correctionAction}>{t('search.correction_apply')}</Text>
      </TouchableOpacity>
    </View>
  )
}

function AiMatchInfo({ item, colors, t }: Pick<SearchViewProps, 'colors' | 't'> & { item: AiProductMatch }) {
  return (
    <View style={styles.aiInfo}>
      <Text numberOfLines={2} style={[styles.aiName, { color: colors.text }]}>{item.name}</Text>
      <Text style={[styles.aiPrice, { color: colors.primary }]}>{item.price ? `¥${item.price}` : ''}</Text>
      {item.score ? (
        <Text style={[styles.aiReason, { color: colors.textSecondary }]}>
          {`${t('search.similarity')} ${(item.score * 100).toFixed(0)}%`}
        </Text>
      ) : null}
    </View>
  )
}

function AiMatchCard({ item, colors, handleProductPress, t }: SearchViewProps & { item: AiProductMatch }) {
  return (
    <TouchableOpacity
      style={[styles.aiCard, { backgroundColor: colors.card, borderColor: colors.border }]}
      onPress={() => handleProductPress(item.productId)}
      accessibilityRole="button"
      accessibilityLabel={item.name}
    >
      <Image accessible={false} source={{ uri: item.pic || '' }} style={styles.aiImage} />
      <AiMatchInfo item={item} colors={colors} t={t} />
    </TouchableOpacity>
  )
}

function AiSectionHeader({ colors, t }: SearchViewProps) {
  return (
    <View style={styles.sectionHeader}>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>
        <IconSymbol name="sparkles" size={16} color={colors.primary} />
        {'  '}{t('search.ai_smart_match')}
      </Text>
    </View>
  )
}

function AiMatchesSection(props: SearchViewProps) {
  const { aiEnabled, aiMatches } = props
  if (!aiEnabled || aiMatches.length === 0) return null
  return (
    <View style={styles.aiSection}>
      <AiSectionHeader {...props} />
      <FlatList
        horizontal data={aiMatches} keyExtractor={(item) => `ai-${item.productId}`}
        showsHorizontalScrollIndicator={false} contentContainerStyle={styles.aiListContent}
        renderItem={({ item }) => <AiMatchCard {...props} item={item} />}
      />
    </View>
  )
}

function HistorySectionHeader({ colors, clearHistory, t }: SearchViewProps) {
  return (
    <View style={styles.sectionHeader}>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>{t('search.history')}</Text>
      <TouchableOpacity onPress={clearHistory} accessibilityRole="button" accessibilityLabel={t('search.clear_history')}>
        <IconSymbol name="trash" size={18} color={colors.textSecondary} />
      </TouchableOpacity>
    </View>
  )
}

function SearchHistoryTag({ item, colors, handleSearch }: Pick<SearchViewProps, 'colors' | 'handleSearch'> & { item: string }) {
  return (
    <TouchableOpacity
      style={[styles.historyTag, { backgroundColor: colors.card, borderColor: colors.border }]}
      onPress={() => handleSearch(item)}
      accessibilityRole="button"
      accessibilityLabel={item}
    >
      <Text style={[styles.historyTagText, { color: colors.text }]}>{item}</Text>
    </TouchableOpacity>
  )
}

function SearchHistorySection(props: SearchViewProps) {
  const { searchHistory, colors, handleSearch } = props
  if (searchHistory.length === 0) return null
  return (
    <View style={styles.section}>
      <HistorySectionHeader {...props} />
      <View style={styles.historyList}>
        {searchHistory.map((item, index) => (
          <SearchHistoryTag key={index} item={item} colors={colors} handleSearch={handleSearch} />
        ))}
      </View>
    </View>
  )
}

function HotSearchSection({ colors, handleSearch, t }: SearchViewProps) {
  return (
    <View style={styles.section}>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>{t('search.hot')}</Text>
      <View style={styles.historyList}>
        {HOT_SEARCHES.map((item) => (
          <TouchableOpacity
            key={item.id}
            style={[styles.historyTag, { backgroundColor: colors.card, borderColor: colors.border }]}
            onPress={() => handleSearch(item.keyword)} accessibilityRole="button" accessibilityLabel={item.keyword}
          >
            <IconSymbol name="flame.fill" size={14} color="#FF6B35" />
            <Text style={[styles.historyTagText, { color: colors.text }]}>{item.keyword}</Text>
          </TouchableOpacity>
        ))}
      </View>
    </View>
  )
}

function SearchStartContent(props: SearchViewProps) {
  return (
    <>
      <SearchHistorySection {...props} />
      <HotSearchSection {...props} />
    </>
  )
}

function ProductCard({ item, colors, handleProductPress }: SearchViewProps & { item: ProductDTOWithId }) {
  return (
    <TouchableOpacity style={[styles.productCard, { backgroundColor: colors.card }]} onPress={() => handleProductPress(item.id)} accessibilityRole="button" accessibilityLabel={item.name}>
      <Image accessible={false} source={{ uri: item.imageUrl || '' }} style={styles.productImage} />
      <View style={styles.productInfo}>
        <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>
          {item.name}
        </Text>
        <Text style={[styles.productPrice, { color: colors.primary }]}>
          ¥{item.price}
        </Text>
        {item.marketPrice && Number(item.marketPrice) > Number(item.price || 0) && (
          <Text style={[styles.productOriginalPrice, { color: colors.textSecondary }]}>
            ¥{item.marketPrice}
          </Text>
        )}
      </View>
    </TouchableOpacity>
  )
}

function LoadingState({ isImageSearching, colors, t }: SearchViewProps) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator size="large" color={colors.primary} />
      <Text style={[styles.loadingText, { color: colors.textSecondary }]}>
        {isImageSearching ? t('search.ai_image_searching') : t('search.loading')}
      </Text>
    </View>
  )
}

function SearchErrorBanner({ searchError, searchResults, aiMatches, colors, t }: SearchViewProps) {
  if (!searchError || (searchResults.length === 0 && aiMatches.length === 0)) return null
  const message = searchError === 'keyword' ? t('search.failed') : t('search.image_search_failed')
  return <Text style={[styles.errorText, { color: colors.textSecondary }]}>{message}</Text>
}

function EmptyState({ colors, t, searchError }: SearchViewProps) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="magnifyingglass" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t(searchError === 'keyword' ? 'search.failed' : searchError === 'image' ? 'search.image_search_failed' : 'search.no_results')}</Text>
    </View>
  )
}

function SearchResultsView(props: SearchViewProps) {
  const { colors, isSearching, isImageSearching, searchResults, aiMatches } = props
  if (isSearching || isImageSearching) return <LoadingState {...props} />
  return (
    <FlatList
      data={searchResults} keyExtractor={(item) => String(item.id)}
      numColumns={2} columnWrapperStyle={styles.row} contentContainerStyle={styles.listContent}
      ListHeaderComponent={
        <>
          <SearchErrorBanner {...props} />
          <CorrectionBanner {...props} />
          <AiMatchesSection {...props} />
        </>
      }
      ListEmptyComponent={aiMatches.length > 0 ? null : <EmptyState {...props} />}
      renderItem={({ item }) => <ProductCard {...props} item={item} />}
    />
  )
}

function SearchView(props: SearchViewProps) {
  const { colors, hasSearched } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <SearchHeader {...props} />
      <View style={styles.content}>
        {hasSearched ? <SearchResultsView {...props} /> : <SearchStartContent {...props} />}
      </View>
    </SafeAreaView>
  )
}

export default function SearchScreen() {
  const controller = useSearchController()
  return <SearchView {...controller} />
}

