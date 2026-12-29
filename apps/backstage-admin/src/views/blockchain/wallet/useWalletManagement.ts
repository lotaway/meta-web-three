import { computed, ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { useI18n } from 'vue-i18n'
import {
  getWalletsAPI,
  getWalletByIdAPI,
  createWalletAPI,
  depositAPI,
  withdrawAPI,
  freezeWalletAPI,
  activateWalletAPI,
  getWalletTransactionsAPI,
  type Wallet,
  type WalletTransaction,
  type WalletQueryParam
} from '@/apis/wallet'

export const useWalletManagement = () => {
  const { t } = useI18n()
const listQuery = ref<WalletQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<Wallet[]>([])
const listLoading = ref(true)
const total = ref(0)

const detailDialogVisible = ref(false)
const createDialogVisible = ref(false)
const transactionDialogVisible = ref(false)
const balanceActionDialogVisible = ref(false)
const transactionActionType = ref<'deposit' | 'withdraw'>('deposit')
const dialogLoading = ref(false)

const selectedWallet = ref<Wallet | null>(null)
const transactions = ref<WalletTransaction[]>([])
const transactionLoading = ref(false)

const formData = ref({
  userId: '',
  chainType: 'ETHEREUM',
  address: ''
})

const transactionForm = ref({
  id: 0,
  amount: 0
})

const chainTypeOptions = [
  { label: 'Ethereum', value: 'ETHEREUM' },
  { label: 'Polygon', value: 'POLYGON' },
  { label: 'BSC', value: 'BSC' },
  { label: 'Solana', value: 'SOLANA' },
  { label: 'Polkadot', value: 'POLKADOT' }
]

const statusOptions = computed(() => [
  { label: t('walletMessages.statusActive'), value: 'ACTIVE' },
  { label: t('walletMessages.statusFrozen'), value: 'FROZEN' },
  { label: t('walletMessages.statusClosed'), value: 'CLOSED' }
])

const transactionTypeOptions = computed(() => [
  { label: t('walletMessages.deposit'), value: 'DEPOSIT' },
  { label: t('walletMessages.withdraw'), value: 'WITHDRAW' },
  { label: t('walletMessages.transferIn'), value: 'TRANSFER_IN' },
  { label: t('walletMessages.transferOut'), value: 'TRANSFER_OUT' }
])

const transactionStatusOptions = computed(() => [
  { label: t('walletMessages.statusPending'), value: 'PENDING' },
  { label: t('walletMessages.statusConfirmed'), value: 'CONFIRMED' },
  { label: t('walletMessages.statusFailed'), value: 'FAILED' }
])

const getList = async () => {
  listLoading.value = true
  try {
    const response = await getWalletsAPI(listQuery.value)
    list.value = response.data || []
    total.value = list.value.length
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
    list.value = []
  } finally {
    listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

const handleSearch = () => getList()

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handleCreate = async () => {
  if (!formData.value.userId.trim() || !formData.value.address.trim()) {
    ElMessage.warning(t('walletMessages.requiredFields'))
    return
  }
  dialogLoading.value = true
  try {
    await createWalletAPI({
      ...formData.value,
      userId: formData.value.userId.trim(),
      address: formData.value.address.trim()
    })
    ElMessage.success(t('message.operationSuccess'))
    createDialogVisible.value = false
    formData.value = { userId: '', chainType: 'ETHEREUM', address: '' }
    getList()
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleViewDetail = async (row: Wallet) => {
  try {
    const response = await getWalletByIdAPI(row.id)
    selectedWallet.value = response.data
    detailDialogVisible.value = true
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleViewTransactions = async (row: Wallet) => {
  selectedWallet.value = row
  transactionLoading.value = true
  transactionDialogVisible.value = true
  try {
    const response = await getWalletTransactionsAPI(row.id)
    transactions.value = response.data || []
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
    transactions.value = []
  } finally {
    transactionLoading.value = false
  }
}

const handleDeposit = async () => {
  if (!Number.isFinite(transactionForm.value.amount) || transactionForm.value.amount <= 0) {
    ElMessage.warning(t('walletMessages.invalidAmount'))
    return
  }
  dialogLoading.value = true
  try {
    await depositAPI(transactionForm.value.id, transactionForm.value.amount)
    ElMessage.success(t('message.operationSuccess'))
    transactionForm.value = { id: 0, amount: 0 }
    balanceActionDialogVisible.value = false
    getList()
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleWithdraw = async () => {
  if (!Number.isFinite(transactionForm.value.amount) || transactionForm.value.amount <= 0) {
    ElMessage.warning(t('walletMessages.invalidAmount'))
    return
  }
  dialogLoading.value = true
  try {
    await withdrawAPI(transactionForm.value.id, transactionForm.value.amount)
    ElMessage.success(t('message.operationSuccess'))
    transactionForm.value = { id: 0, amount: 0 }
    balanceActionDialogVisible.value = false
    getList()
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleFreeze = async (row: Wallet) => {
  try {
    await freezeWalletAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  }
}

const handleActivate = async (row: Wallet) => {
  try {
    await activateWalletAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  }
}

const getStatusLabel = (status: string) => {
  const option = statusOptions.value.find(s => s.value === status)
  return option?.label || status
}

const getChainTypeLabel = (type: string) => {
  const option = chainTypeOptions.find(c => c.value === type)
  return option?.label || type
}

const getTransactionTypeLabel = (type: string) => {
  const option = transactionTypeOptions.value.find(t => t.value === type)
  return option?.label || type
}

const getTransactionStatusLabel = (status: string) => {
  const option = transactionStatusOptions.value.find(s => s.value === status)
  return option?.label || status
}

type StatusTagType = 'info' | 'warning' | 'primary' | 'success' | 'danger'

const getStatusType = (status: string): StatusTagType => {
  const statusMap: Record<string, StatusTagType> = {
    ACTIVE: 'success',
    FROZEN: 'warning',
    CLOSED: 'danger',
    PENDING: 'warning',
    CONFIRMED: 'success',
    FAILED: 'danger'
  }
  return statusMap[status] || 'info'
}

const getChainTypeColor = (type: string): string => {
  const colorMap: Record<string, string> = {
    ETHEREUM: '#627eea',
    POLYGON: '#8247e5',
    BSC: '#f3ba2f',
    SOLANA: '#9945ff',
    POLKADOT: '#e6007a'
  }
  return colorMap[type] || '#666'
}

const openTransactionDialog = (row: Wallet, type: 'deposit' | 'withdraw') => {
  selectedWallet.value = row
  transactionForm.value = { id: row.id, amount: 0 }
  transactionActionType.value = type
  detailDialogVisible.value = false
  balanceActionDialogVisible.value = true
}

const handleTransactionAction = () => {
  return transactionActionType.value === 'deposit' ? handleDeposit() : handleWithdraw()
}

  return {
    t,
    listQuery,
    list,
    listLoading,
    total,
    detailDialogVisible,
    createDialogVisible,
    transactionDialogVisible,
    balanceActionDialogVisible,
    transactionActionType,
    dialogLoading,
    selectedWallet,
    transactions,
    transactionLoading,
    formData,
    transactionForm,
    chainTypeOptions,
    statusOptions,
    transactionTypeOptions,
    transactionStatusOptions,
    getList,
    handleSearch,
    handleReset,
    handleCreate,
    handleViewDetail,
    handleViewTransactions,
    handleDeposit,
    handleWithdraw,
    handleFreeze,
    handleActivate,
    getStatusLabel,
    getChainTypeLabel,
    getTransactionTypeLabel,
    getTransactionStatusLabel,
    getStatusType,
    getChainTypeColor,
    openTransactionDialog,
    handleTransactionAction
  }
}
