import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import {
  listAssets,
  getAsset,
  createAsset,
  updateAsset,
  deleteAsset,
  transferAsset,
  getAssetStatistics,
  type FixedAsset,
  type FixedAssetCreateParams,
  type AssetStatistics
} from '@/apis/asset'

function createAssetForm(): FixedAssetCreateParams {
  return {
    assetCode: '', assetName: '', assetCategory: '', specification: '', model: '', serialNumber: '',
    supplierId: undefined, supplierName: '', manufacturer: '', purchaseDate: '', originalValue: 0,
    residualValue: 0, usefulLife: 0, depreciationMethod: 'STRAIGHT_LINE', departmentId: undefined,
    departmentName: '', location: '', custodian: '', remark: ''
  }
}

function createAssetCardViewState(t: ReturnType<typeof useI18n>['t']) {
  const isEdit = ref(false)
  return {
    loading: ref(false),
    statsLoading: ref(false),
    dialogVisible: ref(false),
    transferDialogVisible: ref(false),
    isEdit,
    currentId: ref<number | null>(null),
    dialogTitle: computed(() => t(isEdit.value ? 'assetCard.editTitle' : 'assetCard.addTitle')),
    statistics: ref<AssetStatistics>({
      totalCount: 0, totalOriginalValue: 0, totalNetValue: 0,
      totalAccumulatedDepreciation: 0, categoryDistribution: [], departmentDistribution: [], statusDistribution: []
    }),
    assetList: ref<FixedAsset[]>([]),
    currentPage: ref(1),
    pageSize: ref(10),
    searchParams: reactive({ status: '', category: '' })
  }
}

function createAssetCardFormState() {
  return {
    createAssetForm,
    formData: reactive<FixedAssetCreateParams>(createAssetForm()),
    transferForm: reactive({ newDepartmentId: 0, newDepartmentName: '', newLocation: '', newCustodian: '' }),
    formRef: ref(),
    transferFormRef: ref()
  }
}

function createAssetCardOptions(t: ReturnType<typeof useI18n>['t']) {
  const rules = computed(() => ({
    assetCode: [{ required: true, message: t('assetCard.enterAssetCode'), trigger: 'blur' }],
    assetName: [{ required: true, message: t('assetCard.enterAssetName'), trigger: 'blur' }],
    assetCategory: [{ required: true, message: t('assetCard.selectCategory'), trigger: 'change' }],
    purchaseDate: [{ required: true, message: t('assetCard.selectPurchaseDate'), trigger: 'change' }],
    originalValue: [{ required: true, message: t('assetCard.enterOriginalValue'), trigger: 'blur' }],
    usefulLife: [{ required: true, message: t('assetCard.enterUsefulLife'), trigger: 'blur' }],
    depreciationMethod: [{ required: true, message: t('assetCard.selectDepreciationMethod'), trigger: 'change' }]
  }))
  return { rules, statusOptions: createAssetStatusOptions(t), categoryOptions: createAssetCategoryOptions(t), depreciationMethodOptions: createDepreciationOptions(t) }
}

function createAssetStatusOptions(t: ReturnType<typeof useI18n>['t']) {
  return computed(() => [
    { value: 'IN_USE', label: t('assetCard.statuses.inUse') },
    { value: 'IDLE', label: t('assetCard.statuses.idle') },
    { value: 'UNDER_MAINTENANCE', label: t('assetCard.statuses.underMaintenance') },
    { value: 'DISPOSED', label: t('assetCard.statuses.disposed') }
  ])
}

function createAssetCategoryOptions(t: ReturnType<typeof useI18n>['t']) {
  return computed(() => [
    { value: 'ELECTRONIC', label: t('assetCard.categories.electronic') },
    { value: 'FURNITURE', label: t('assetCard.categories.furniture') },
    { value: 'VEHICLE', label: t('assetCard.categories.vehicle') },
    { value: 'MACHINERY', label: t('assetCard.categories.machinery') },
    { value: 'BUILDING', label: t('assetCard.categories.building') },
    { value: 'OTHER', label: t('assetCard.categories.other') }
  ])
}

function createDepreciationOptions(t: ReturnType<typeof useI18n>['t']) {
  return computed(() => [
    { value: 'STRAIGHT_LINE', label: t('assetCard.depreciationMethods.straightLine') },
    { value: 'DOUBLE_DECLINING', label: t('assetCard.depreciationMethods.doubleDeclining') },
    { value: 'SUM_OF_YEARS', label: t('assetCard.depreciationMethods.sumOfYears') }
  ])
}

function createAssetCardState(t: ReturnType<typeof useI18n>['t']) {
  return { ...createAssetCardViewState(t), ...createAssetCardFormState(), ...createAssetCardOptions(t) }
}

type AssetCardState = ReturnType<typeof createAssetCardState>

async function loadAssetStatistics(state: AssetCardState, t: ReturnType<typeof useI18n>['t']) {
  state.statsLoading.value = true
  try {
    const response = await getAssetStatistics()
    state.statistics.value = response.data || state.statistics.value
  } catch (error: unknown) {
    console.error('Failed to load asset statistics', error)
    ElMessage.error(t('assetCard.loadStatisticsFailed'))
  } finally {
    state.statsLoading.value = false
  }
}

async function loadAssetList(state: AssetCardState, t: ReturnType<typeof useI18n>['t']) {
  state.loading.value = true
  try {
    const params = {
      ...(state.searchParams.status && { status: state.searchParams.status }),
      ...(state.searchParams.category && { category: state.searchParams.category })
    }
    const response = await listAssets(params)
    state.assetList.value = response.data || []
    const totalPages = Math.max(1, Math.ceil(state.assetList.value.length / state.pageSize.value))
    state.currentPage.value = Math.min(state.currentPage.value, totalPages)
  } catch (error: unknown) {
    console.error('Failed to load assets', error)
    ElMessage.error(t('assetCard.loadListFailed'))
  } finally {
    state.loading.value = false
  }
}

function createAssetCardDataActions(state: AssetCardState, t: ReturnType<typeof useI18n>['t']) {
  const loadStatistics = () => loadAssetStatistics(state, t)
  const loadData = () => loadAssetList(state, t)
  const handleSearch = () => {
    state.currentPage.value = 1
    void loadData()
  }
  const handleReset = () => {
    state.searchParams.status = ''
    state.searchParams.category = ''
    state.currentPage.value = 1
    void loadData()
  }
  const handlePageChange = (page: number) => { state.currentPage.value = page }
  const handleSizeChange = (size: number) => {
    state.pageSize.value = size
    state.currentPage.value = 1
  }
  return { loadStatistics, loadData, handleSearch, handleReset, handlePageChange, handleSizeChange }
}

type AssetCardDataActions = ReturnType<typeof createAssetCardDataActions>

function createAssetCardDisplayActions(state: AssetCardState, locale: ReturnType<typeof useI18n>['locale']) {
  const formatMoney = (value: number | undefined | null) => {
    if (value === undefined || value === null) return '0.00'
    const formatLocale = locale.value === 'zh-CN' ? 'zh-CN' : 'en-US'
    return new Intl.NumberFormat(formatLocale, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
  }
  const getStatusLabel = (status: string) => state.statusOptions.value.find(option => option.value === status)?.label || status
  const getDepreciationMethodLabel = (method: string) => state.depreciationMethodOptions.value.find(option => option.value === method)?.label || method
  const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
    const types: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
      IN_USE: 'success', IDLE: 'info', UNDER_MAINTENANCE: 'warning', DISPOSED: 'danger'
    }
    return types[status] || 'info'
  }
  return { formatMoney, getStatusLabel, getDepreciationMethodLabel, getStatusType }
}

function resetAssetForm(state: AssetCardState) {
  Object.assign(state.formData, createAssetForm())
}

function openAssetDialog(state: AssetCardState) {
  state.isEdit.value = false
  state.currentId.value = null
  resetAssetForm(state)
  state.dialogVisible.value = true
}

async function editAssetDialog(state: AssetCardState, row: FixedAsset, t: ReturnType<typeof useI18n>['t']) {
  try {
    const response = await getAsset(row.id)
    Object.assign(state.formData, createAssetForm(), response.data)
    state.isEdit.value = true
    state.currentId.value = row.id
    state.dialogVisible.value = true
  } catch (error: unknown) {
    console.error('Failed to load asset detail', error)
    ElMessage.error(t('assetCard.loadDetailFailed'))
  }
}

async function deleteAssetAction(row: FixedAsset, data: AssetCardDataActions, t: ReturnType<typeof useI18n>['t']) {
  try {
    await ElMessageBox.confirm(t('assetCard.confirmDelete', { assetName: row.assetName }), t('common.confirm'), { type: 'warning' })
    await deleteAsset(row.id)
    ElMessage.success(t('assetCard.deleteSuccess'))
    await Promise.all([data.loadData(), data.loadStatistics()])
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete asset', error)
    ElMessage.error(t('assetCard.deleteFailed'))
  }
}

function openAssetTransferDialog(state: AssetCardState, row: FixedAsset) {
  state.currentId.value = row.id
  state.transferForm.newDepartmentId = row.departmentId || 0
  state.transferForm.newDepartmentName = row.departmentName || ''
  state.transferForm.newLocation = row.location || ''
  state.transferForm.newCustodian = row.custodian || ''
  state.transferDialogVisible.value = true
}

async function persistAsset(state: AssetCardState, data: AssetCardDataActions, t: ReturnType<typeof useI18n>['t']) {
  if (state.isEdit.value && state.currentId.value) {
    await updateAsset(state.currentId.value, { ...state.formData, id: state.currentId.value })
    ElMessage.success(t('assetCard.updateSuccess'))
  } else {
    await createAsset(state.formData)
    ElMessage.success(t('assetCard.createSuccess'))
  }
  state.dialogVisible.value = false
  await Promise.all([data.loadData(), data.loadStatistics()])
}

async function submitAssetForm(state: AssetCardState, data: AssetCardDataActions, t: ReturnType<typeof useI18n>['t']) {
  if (!state.formRef.value) return
  if (!await state.formRef.value.validate().catch(() => false)) return
  await persistAsset(state, data, t)
}

async function submitAssetTransfer(state: AssetCardState, data: AssetCardDataActions, t: ReturnType<typeof useI18n>['t']) {
  if (!state.transferFormRef.value || !state.currentId.value) return
  if (!await state.transferFormRef.value.validate().catch(() => false)) return
  try {
    await transferAsset(state.currentId.value, state.transferForm)
    ElMessage.success(t('assetCard.transferSuccess'))
    state.transferDialogVisible.value = false
    await Promise.all([data.loadData(), data.loadStatistics()])
  } catch (error: unknown) {
    console.error('Failed to transfer asset', error)
    ElMessage.error(t('assetCard.transferFailed'))
  }
}

function createAssetCardDialogActions(state: AssetCardState, data: AssetCardDataActions, t: ReturnType<typeof useI18n>['t']) {
  return {
    handleAdd: () => openAssetDialog(state),
    handleEdit: (row: FixedAsset) => editAssetDialog(state, row, t),
    handleDelete: (row: FixedAsset) => deleteAssetAction(row, data, t),
    handleTransfer: (row: FixedAsset) => openAssetTransferDialog(state, row),
    saveAsset: () => persistAsset(state, data, t),
    submitForm: () => submitAssetForm(state, data, t),
    submitTransfer: () => submitAssetTransfer(state, data, t),
    resetForm: () => resetAssetForm(state),
    cancelDialog: () => {
      state.dialogVisible.value = false
      resetAssetForm(state)
    }
  }
}

export const useAssetCardManagement = () => {
  const { t, locale } = useI18n()
  const state = createAssetCardState(t)
  const dataActions = createAssetCardDataActions(state, t)
  const displayActions = createAssetCardDisplayActions(state, locale)
  const dialogActions = createAssetCardDialogActions(state, dataActions, t)
  const total = computed(() => state.assetList.value.length)
  const paginatedAssetList = computed(() => {
    const start = (state.currentPage.value - 1) * state.pageSize.value
    return state.assetList.value.slice(start, start + state.pageSize.value)
  })
  onMounted(() => { void Promise.all([dataActions.loadData(), dataActions.loadStatistics()]) })
  return { ...state, ...dataActions, ...displayActions, ...dialogActions, total, paginatedAssetList }
}
