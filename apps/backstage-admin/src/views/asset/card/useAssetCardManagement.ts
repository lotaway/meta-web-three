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

export const useAssetCardManagement = () => {
  const { t, locale } = useI18n()
  const loading = ref(false)
  const statsLoading = ref(false)
  const dialogVisible = ref(false)
  const transferDialogVisible = ref(false)
  const isEdit = ref(false)
  const currentId = ref<number | null>(null)

  const statistics = ref<AssetStatistics>({
    totalCount: 0,
    totalOriginalValue: 0,
    totalNetValue: 0,
    totalAccumulatedDepreciation: 0,
    categoryDistribution: [],
    departmentDistribution: [],
    statusDistribution: []
  })

  const assetList = ref<FixedAsset[]>([])
  const currentPage = ref(1)
  const pageSize = ref(10)
  const total = computed(() => assetList.value.length)
  const paginatedAssetList = computed(() => {
    const start = (currentPage.value - 1) * pageSize.value
    return assetList.value.slice(start, start + pageSize.value)
  })

  const searchParams = reactive({
    status: '',
    category: ''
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

  const formData = reactive<FixedAssetCreateParams>(createAssetForm())
  const transferForm = reactive({
    newDepartmentId: 0,
    newDepartmentName: '',
    newLocation: '',
    newCustodian: ''
  })

  const formRef = ref()
  const transferFormRef = ref()

  const dialogTitle = computed(() => t(isEdit.value ? 'assetCard.editTitle' : 'assetCard.addTitle'))

  const rules = computed(() => ({
    assetCode: [{ required: true, message: t('assetCard.enterAssetCode'), trigger: 'blur' }],
    assetName: [{ required: true, message: t('assetCard.enterAssetName'), trigger: 'blur' }],
    assetCategory: [{ required: true, message: t('assetCard.selectCategory'), trigger: 'change' }],
    purchaseDate: [{ required: true, message: t('assetCard.selectPurchaseDate'), trigger: 'change' }],
    originalValue: [{ required: true, message: t('assetCard.enterOriginalValue'), trigger: 'blur' }],
    usefulLife: [{ required: true, message: t('assetCard.enterUsefulLife'), trigger: 'blur' }],
    depreciationMethod: [{ required: true, message: t('assetCard.selectDepreciationMethod'), trigger: 'change' }]
  }))

  const statusOptions = computed(() => [
    { value: 'IN_USE', label: t('assetCard.statuses.inUse') },
    { value: 'IDLE', label: t('assetCard.statuses.idle') },
    { value: 'UNDER_MAINTENANCE', label: t('assetCard.statuses.underMaintenance') },
    { value: 'DISPOSED', label: t('assetCard.statuses.disposed') }
  ])

  const categoryOptions = computed(() => [
    { value: 'ELECTRONIC', label: t('assetCard.categories.electronic') },
    { value: 'FURNITURE', label: t('assetCard.categories.furniture') },
    { value: 'VEHICLE', label: t('assetCard.categories.vehicle') },
    { value: 'MACHINERY', label: t('assetCard.categories.machinery') },
    { value: 'BUILDING', label: t('assetCard.categories.building') },
    { value: 'OTHER', label: t('assetCard.categories.other') }
  ])

  const depreciationMethodOptions = computed(() => [
    { value: 'STRAIGHT_LINE', label: t('assetCard.depreciationMethods.straightLine') },
    { value: 'DOUBLE_DECLINING', label: t('assetCard.depreciationMethods.doubleDeclining') },
    { value: 'SUM_OF_YEARS', label: t('assetCard.depreciationMethods.sumOfYears') }
  ])

  const formatMoney = (value: number | undefined | null) => {
    if (value === undefined || value === null) return '0.00'
    const formatLocale = locale.value === 'zh-CN' ? 'zh-CN' : 'en-US'
    return new Intl.NumberFormat(formatLocale, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    }).format(value)
  }

  const getStatusLabel = (status: string) =>
    statusOptions.value.find(option => option.value === status)?.label || status

  const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
    const types: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
      IN_USE: 'success',
      IDLE: 'info',
      UNDER_MAINTENANCE: 'warning',
      DISPOSED: 'danger'
    }
    return types[status] || 'info'
  }

  const getDepreciationMethodLabel = (method: string) =>
    depreciationMethodOptions.value.find(option => option.value === method)?.label || method

  const loadStatistics = async () => {
    statsLoading.value = true
    try {
      const response = await getAssetStatistics()
      statistics.value = response.data || statistics.value
    } catch (error) {
      console.error('Failed to load asset statistics', error)
      ElMessage.error(t('assetCard.loadStatisticsFailed'))
    } finally {
      statsLoading.value = false
    }
  }

  const loadData = async () => {
    loading.value = true
    try {
      const params = {
        ...(searchParams.status && { status: searchParams.status }),
        ...(searchParams.category && { category: searchParams.category })
      }
      const response = await listAssets(params)
      assetList.value = response.data || []
      currentPage.value = Math.min(currentPage.value, Math.max(1, Math.ceil(total.value / pageSize.value)))
    } catch (error) {
      console.error('Failed to load assets', error)
      ElMessage.error(t('assetCard.loadListFailed'))
    } finally {
      loading.value = false
    }
  }

  const handleSearch = () => {
    currentPage.value = 1
    void loadData()
  }

  const handleReset = () => {
    searchParams.status = ''
    searchParams.category = ''
    currentPage.value = 1
    void loadData()
  }

  const handlePageChange = (page: number) => {
    currentPage.value = page
  }

  const handleSizeChange = (size: number) => {
    pageSize.value = size
    currentPage.value = 1
  }

  const handleAdd = () => {
    isEdit.value = false
    currentId.value = null
    resetForm()
    dialogVisible.value = true
  }

  const handleEdit = async (row: FixedAsset) => {
    try {
      const response = await getAsset(row.id)
      Object.assign(formData, createAssetForm(), response.data)
      isEdit.value = true
      currentId.value = row.id
      dialogVisible.value = true
    } catch (error) {
      console.error('Failed to load asset detail', error)
      ElMessage.error(t('assetCard.loadDetailFailed'))
    }
  }

  const handleDelete = async (row: FixedAsset) => {
    try {
      await ElMessageBox.confirm(
        t('assetCard.confirmDelete', { assetName: row.assetName }),
        t('common.confirm'),
        { type: 'warning' }
      )
      await deleteAsset(row.id)
      ElMessage.success(t('assetCard.deleteSuccess'))
      await Promise.all([loadData(), loadStatistics()])
    } catch (error) {
      if (error === 'cancel' || error === 'close') return
      console.error('Failed to delete asset', error)
      ElMessage.error(t('assetCard.deleteFailed'))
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
        ElMessage.success(t('assetCard.updateSuccess'))
      } else {
        await createAsset(formData)
        ElMessage.success(t('assetCard.createSuccess'))
      }
      dialogVisible.value = false
      await Promise.all([loadData(), loadStatistics()])
    } catch (error) {
      console.error('Failed to save asset', error)
      ElMessage.error(t('assetCard.saveFailed'))
    }
  }

  const submitForm = async () => {
    if (!formRef.value) return
    const valid = await formRef.value.validate().catch(() => false)
    if (!valid) return
    await saveAsset()
  }

  const submitTransfer = async () => {
    if (!transferFormRef.value || !currentId.value) return
    const valid = await transferFormRef.value.validate().catch(() => false)
    if (!valid) return
    try {
      await transferAsset(currentId.value, transferForm)
      ElMessage.success(t('assetCard.transferSuccess'))
      transferDialogVisible.value = false
      await Promise.all([loadData(), loadStatistics()])
    } catch (error) {
      console.error('Failed to transfer asset', error)
      ElMessage.error(t('assetCard.transferFailed'))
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
    void Promise.all([loadData(), loadStatistics()])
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
    paginatedAssetList,
    total,
    currentPage,
    pageSize,
    searchParams,
    createAssetForm,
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