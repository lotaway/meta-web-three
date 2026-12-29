import { StyleSheet } from 'react-native'

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: '#eee',
  },
  backBtn: { padding: 8 },
  searchBar: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    borderRadius: 20,
    paddingHorizontal: 12,
    paddingVertical: 8,
    marginHorizontal: 8,
    borderWidth: 1,
  },
  searchInput: {
    flex: 1,
    marginLeft: 8,
    fontSize: 14,
  },
  imageBtn: {
    padding: 8,
  },
  searchBtn: {
    paddingHorizontal: 12,
  },
  searchBtnText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#333',
  },
  content: { flex: 1 },
  section: {
    padding: 16,
  },
  sectionHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 12,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600',
  },
  historyList: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  historyTag: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 16,
    borderWidth: 1,
    gap: 6,
  },
  historyTagText: {
    fontSize: 14,
  },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
  },
  loadingText: {
    marginTop: 12,
    fontSize: 14,
  },
  emptyContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingTop: 80,
  },
  emptyText: {
    marginTop: 12,
    fontSize: 14,
  },
  errorText: { paddingHorizontal: 16, paddingVertical: 8, fontSize: 13 },
  listContent: {
    padding: 8,
  },
  row: {
    justifyContent: 'space-between',
    marginBottom: 12,
  },
  productCard: {
    width: '48%',
    borderRadius: 8,
    overflow: 'hidden',
  },
  productImage: {
    width: '100%',
    aspectRatio: 1,
    borderRadius: 8,
  },
  productInfo: {
    padding: 8,
  },
  productName: {
    fontSize: 14,
    lineHeight: 20,
    marginBottom: 4,
  },
  productPrice: {
    fontSize: 16,
    fontWeight: 'bold',
  },
  productOriginalPrice: {
    fontSize: 12,
    textDecorationLine: 'line-through',
  },
  correctionBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 8,
    marginHorizontal: 8,
    borderRadius: 8,
    paddingHorizontal: 12,
    paddingVertical: 8,
    gap: 6,
  },
  correctionText: {
    flex: 1,
    color: '#fff',
    fontSize: 13,
  },
  correctionStrong: {
    fontWeight: '700',
  },
  correctionAction: {
    color: '#fff',
    fontSize: 13,
    fontWeight: '700',
    textDecorationLine: 'underline',
  },
  aiSection: {
    marginBottom: 8,
  },
  aiListContent: {
    paddingHorizontal: 8,
    gap: 10,
  },
  aiCard: {
    width: 140,
    borderRadius: 8,
    overflow: 'hidden',
    borderWidth: 1,
  },
  aiImage: {
    width: '100%',
    aspectRatio: 1,
  },
  aiInfo: {
    padding: 8,
  },
  aiName: {
    fontSize: 13,
    lineHeight: 18,
    marginBottom: 4,
  },
  aiPrice: {
    fontSize: 15,
    fontWeight: 'bold',
  },
  aiReason: {
    fontSize: 11,
    marginTop: 4,
  },
})
