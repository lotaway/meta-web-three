import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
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
import { getLocale, t } from '@/locales'

export function useAssetCard() {
const loading = ref(false)
const statsLoading = ref(false)
const dialogVisible = ref(false)
const transferDialogVisible = ref(false)
const dialogTitle = ref('')
const isEdit = ref(false)
const currentId = ref<number | null>(null)

// Statistics
const statistics = ref<AssetStatistics>({
  totalCount: 0,
  totalOriginalValue: 0,
  totalNetValue: 0,
  totalAccumulatedDepreciation: 0,
  categoryDistribution: [],
  departmentDistribution: [],
  statusDistribution: []
})

// List data
const assetList = ref<FixedAsset[]>([])
const filteredAssetList = computed(() => assetList.value)
const total = computed(() => filteredAssetList.value.length)
const pagedAssetList = computed(() => {
  const start = (currentPage.value - 1) * pageSize.value
  return filteredAssetList.value.slice(start, start + pageSize.value)
})
const currentPage = ref(1)
const pageSize = ref(10)

// Search params
const searchParams = reactive({
  status: '',
  category: '',
})

const createAssetForm = (): FixedAssetCreateParams => ({
  assetCode: '',
  assetName: '',
  assetCategory: '',
  specification: '',
  model: '',
  serialNumber: '',
  supplierId: undefined,
  supplierName: '',
  manufacturer: '',
  purchaseDate: '',
  originalValue: 0,
  residualValue: 0,
  usefulLife: 0,
  depreciationMethod: 'STRAIGHT_LINE',
  departmentId: undefined,
  departmentName: '',
  location: '',
  custodian: '',
  remark: ''
})

// Form data
const formData = reactive<FixedAssetCreateParams>(createAssetForm())

// Transfer form
const transferForm = reactive({
  newDepartmentId: 0,
  newDepartmentName: '',
  newLocation: '',
  newCustodian: ''
})

// Form rules
const rules = computed(() => ({
  assetCode: [{ required: true, message: t('asset.validationAssetCode'), trigger: 'blur' }],
  assetName: [{ required: true, message: t('asset.validationAssetName'), trigger: 'blur' }],
  assetCategory: [{ required: true, message: t('asset.validationCategory'), trigger: 'change' }],
  purchaseDate: [{ required: true, message: t('asset.validationPurchaseDate'), trigger: 'change' }],
  originalValue: [{ required: true, message: t('asset.validationOriginalValue'), trigger: 'blur' }],
  usefulLife: [{ required: true, message: t('asset.validationUsefulLife'), trigger: 'blur' }],
  depreciationMethod: [{ required: true, message: t('asset.validationDepreciationMethod'), trigger: 'change' }]
}))

const formRef = ref()
const transferFormRef = ref()

const statusOptions = computed(() => [
  { value: 'IN_USE', label: t('asset.statusInUse') },
  { value: 'IDLE', label: t('asset.statusIdle') },
  { value: 'UNDER_MAINTENANCE', label: t('asset.statusUnderMaintenance') },
  { value: 'DISPOSED', label: t('asset.statusDisposed') }
])

const categoryOptions = computed(() => [
  { value: 'ELECTRONIC', label: t('asset.categoryElectronic') },
  { value: 'FURNITURE', label: t('asset.categoryFurniture') },
  { value: 'VEHICLE', label: t('asset.categoryVehicle') },
  { value: 'MACHINERY', label: t('asset.categoryMachinery') },
  { value: 'BUILDING', label: t('asset.categoryBuilding') },
  { value: 'OTHER', label: t('asset.categoryOther') }
])

const depreciationMethodOptions = computed(() => [
  { value: 'STRAIGHT_LINE', label: t('asset.methodStraightLine') },
  { value: 'DOUBLE_DECLINING', label: t('asset.methodDoubleDeclining') },
  { value: 'SUM_OF_YEARS', label: t('asset.methodSumOfYears') }
])

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const getStatusLabel = (status: string) => {
  const map: Record<string, string> = {
    IN_USE: t('asset.statusInUse'),
    IDLE: t('asset.statusIdle'),
    UNDER_MAINTENANCE: t('asset.statusUnderMaintenance'),
    DISPOSED: t('asset.statusDisposed')
  }
  return map[status] || status
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    IN_USE: 'success',
    IDLE: 'info',
    UNDER_MAINTENANCE: 'warning',
    DISPOSED: 'danger'
  }
  return map[status] || 'info'
}

const getDepreciationMethodLabel = (method: string) => {
  const map: Record<string, string> = {
    STRAIGHT_LINE: t('asset.methodStraightLine'),
    DOUBLE_DECLINING: t('asset.methodDoubleDeclining'),
    SUM_OF_YEARS: t('asset.methodSumOfYears')
  }
  return map[method] || method
}

const loadStatistics = async () => {
  statsLoading.value = true
  try {
    const response = await getAssetStatistics()
    statistics.value = response.data || statistics.value
  } catch (error) {
    console.error(error)
    ElMessage.error(t('asset.loadStatisticsFailed'))
  } finally {
    statsLoading.value = false
  }
}

const loadData = async () => {
  loading.value = true
  try {
    const params = {
      ...(searchParams.status && { status: searchParams.status }),
      ...(searchParams.category && { category: searchParams.category }),
    }
    const response = await listAssets(params)
    assetList.value = response.data || []
  } catch (error) {
    console.error(error)
    ElMessage.error(t('asset.loadFailed'))
  } finally {
    loading.value = false
  }
}

const handleSearch = () => {
  currentPage.value = 1
  loadData()
}

const handleReset = () => {
  searchParams.status = ''
  searchParams.category = ''
  currentPage.value = 1
  loadData()
}

const handlePageChange = (page: number) => {
  currentPage.value = page
}

const handleSizeChange = (size: number) => {
  pageSize.value = size
  currentPage.value = 1
}

const handleAdd = () => {
  dialogTitle.value = t('asset.addAsset')
  isEdit.value = false
  currentId.value = null
  resetForm()
  dialogVisible.value = true
}

const handleEdit = async (row: FixedAsset) => {
  dialogTitle.value = t('asset.editAsset')
  isEdit.value = true
  currentId.value = row.id
  try {
    const response = await getAsset(row.id)
    Object.assign(formData, response.data)
  } catch (error) {
    console.error(error)
    ElMessage.error(t('asset.detailLoadFailed'))
    return
  }
  dialogVisible.value = true
}

const handleDelete = async (row: FixedAsset) => {
  try {
    await ElMessageBox.confirm(
      t('asset.deleteConfirm'),
      t('common.confirm'),
      { type: 'warning' }
    )
    await deleteAsset(row.id)
    ElMessage.success(t('asset.deleteSuccess'))
    await Promise.all([loadData(), loadStatistics()])
  } catch (error: unknown) {
    if (error !== 'cancel') {
      console.error(error)
      ElMessage.error(t('asset.deleteFailed'))
    }
  }
}

const handleTransfer = (row: FixedAsset) => {
  currentId.value = row.id
  transferForm.newDepartmentId = row.departmentId || 0
  transferForm.newDepartmentName = row.departmentName || ''
  transferForm.newLocation = row.location || ''
  transferForm.newCustodian = row.custodian || ''
  transferDialogVisible.value = true
}

const saveAsset = async () => {
  try {
    if (isEdit.value && currentId.value) {
      await updateAsset(currentId.value, { ...formData, id: currentId.value })
      ElMessage.success(t('asset.updateSuccess'))
    } else {
      await createAsset(formData)
      ElMessage.success(t('asset.createSuccess'))
    }
    dialogVisible.value = false
    loadData()
    loadStatistics()
  } catch (error) {
    console.error(error)
    ElMessage.error(t('asset.saveFailed'))
  }
}

const submitForm = async () => {
  if (!formRef.value) return
  const valid = await formRef.value.validate().catch(() => false)
  if (valid) await saveAsset()
}

const submitTransfer = async () => {
  if (!transferFormRef.value) return
  const valid = await transferFormRef.value.validate().catch(() => false)
  if (!valid || !currentId.value) return
  try {
    await transferAsset(currentId.value, transferForm)
    ElMessage.success(t('asset.transferSuccess'))
    transferDialogVisible.value = false
    await Promise.all([loadData(), loadStatistics()])
  } catch (error) {
    console.error(error)
    ElMessage.error(t('asset.transferFailed'))
  }
}

const resetForm = () => {
  Object.assign(formData, createAssetForm())
}

const cancelDialog = () => {
  dialogVisible.value = false
  resetForm()
}

onMounted(() => {
  loadData()
  loadStatistics()
})

return {
  loading,
  statsLoading,
  dialogVisible,
  transferDialogVisible,
  dialogTitle,
  isEdit,
  currentId,
  statistics,
  assetList,
  pagedAssetList,
  total,
  currentPage,
  pageSize,
  searchParams,
  formData,
  transferForm,
  rules,
  formRef,
  transferFormRef,
  statusOptions,
  categoryOptions,
  depreciationMethodOptions,
  formatMoney,
  getStatusLabel,
  getStatusType,
  getDepreciationMethodLabel,
  loadStatistics,
  loadData,
  handleSearch,
  handleReset,
  handlePageChange,
  handleSizeChange,
  handleAdd,
  handleEdit,
  handleDelete,
  handleTransfer,
  saveAsset,
  submitForm,
  submitTransfer,
  resetForm,
  cancelDialog
}
}
