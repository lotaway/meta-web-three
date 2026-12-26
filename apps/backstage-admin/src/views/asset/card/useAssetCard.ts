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
import { t } from '@/locales'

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
  departmentId: null as number | null,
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
const rules = {
  assetCode: [{ required: true, message: 'Please enter asset code', trigger: 'blur' }],
  assetName: [{ required: true, message: 'Please enter asset name', trigger: 'blur' }],
  assetCategory: [{ required: true, message: 'Please select asset category', trigger: 'change' }],
  purchaseDate: [{ required: true, message: 'Please select purchase date', trigger: 'change' }],
  originalValue: [{ required: true, message: 'Please enter original value', trigger: 'blur' }],
  usefulLife: [{ required: true, message: 'Please enter useful life', trigger: 'blur' }],
  depreciationMethod: [{ required: true, message: 'Please select depreciation method', trigger: 'change' }]
}

const formRef = ref()
const transferFormRef = ref()

const statusOptions = [
  { value: 'IN_USE', label: 'In Use' },
  { value: 'IDLE', label: 'Idle' },
  { value: 'UNDER_MAINTENANCE', label: 'Under Maintenance' },
  { value: 'DISPOSED', label: 'Disposed' }
]

const categoryOptions = [
  { value: 'ELECTRONIC', label: 'Electronic Equipment' },
  { value: 'FURNITURE', label: 'Furniture' },
  { value: 'VEHICLE', label: 'Vehicle' },
  { value: 'MACHINERY', label: 'Machinery' },
  { value: 'BUILDING', label: 'Building' },
  { value: 'OTHER', label: 'Other' }
]

const depreciationMethodOptions = [
  { value: 'STRAIGHT_LINE', label: 'Straight Line' },
  { value: 'DOUBLE_DECLINING', label: 'Double Declining Balance' },
  { value: 'SUM_OF_YEARS', label: 'Sum of Years Digits' }
]

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const getStatusLabel = (status: string) => {
  const map: Record<string, string> = {
    IN_USE: 'In Use',
    IDLE: 'Idle',
    UNDER_MAINTENANCE: 'Under Maintenance',
    DISPOSED: 'Disposed'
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
    STRAIGHT_LINE: 'Straight Line',
    DOUBLE_DECLINING: 'Double Declining',
    SUM_OF_YEARS: 'Sum of Years'
  }
  return map[method] || method
}

const loadStatistics = async () => {
  statsLoading.value = true
  try {
    const response = await getAssetStatistics()
    statistics.value = response.data || statistics.value
  } catch (error) {
    console.error('Failed to load statistics:', error)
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
      ...(searchParams.departmentId && { departmentId: searchParams.departmentId })
    }
    const response = await listAssets(params)
    assetList.value = response.data || []
  } catch (error) {
    console.error('Failed to load assets:', error)
    ElMessage.error('Failed to load asset list')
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
  searchParams.departmentId = null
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
  dialogTitle.value = 'Add Asset'
  isEdit.value = false
  currentId.value = null
  resetForm()
  dialogVisible.value = true
}

const handleEdit = async (row: FixedAsset) => {
  dialogTitle.value = 'Edit Asset'
  isEdit.value = true
  currentId.value = row.id
  try {
    const response = await getAsset(row.id)
    Object.assign(formData, response.data)
  } catch (error) {
    console.error('Failed to load asset detail:', error)
    ElMessage.error('Failed to load asset detail')
  }
  dialogVisible.value = true
}

const handleDelete = async (row: FixedAsset) => {
  try {
    await ElMessageBox.confirm(
      `Are you sure you want to delete asset ${row.assetName}?`,
      'Confirm Delete',
      { type: 'warning' }
    )
    await deleteAsset(row.id)
    ElMessage.success('Asset deleted successfully')
    loadData()
    loadStatistics()
  } catch (error: any) {
    if (error !== 'cancel') {
      console.error('Failed to delete asset:', error)
      ElMessage.error('Failed to delete asset')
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
      ElMessage.success('Asset updated successfully')
    } else {
      await createAsset(formData)
      ElMessage.success('Asset created successfully')
    }
    dialogVisible.value = false
    loadData()
    loadStatistics()
  } catch (error) {
    console.error('Failed to save asset:', error)
    ElMessage.error('Failed to save asset')
  }
}

const submitForm = async () => {
  if (!formRef.value) return
  await formRef.value.validate(async (valid: boolean) => {
    if (!valid) return
    await saveAsset()
  })
}

const submitTransfer = async () => {
  if (!transferFormRef.value) return
  await transferFormRef.value.validate(async (valid: boolean) => {
    if (!valid || !currentId.value) return
    try {
      await transferAsset(currentId.value, transferForm)
      ElMessage.success('Asset transferred successfully')
      transferDialogVisible.value = false
      loadData()
    } catch (error) {
      console.error('Failed to transfer asset:', error)
      ElMessage.error('Failed to transfer asset')
    }
  })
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
