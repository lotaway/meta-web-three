import { ref, onMounted } from 'vue'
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

const statusOptions = [
  { label: 'Active', value: 'ACTIVE' },
  { label: 'Frozen', value: 'FROZEN' },
  { label: 'Closed', value: 'CLOSED' }
]

const transactionTypeOptions = [
  { label: 'Deposit', value: 'DEPOSIT' },
  { label: 'Withdraw', value: 'WITHDRAW' },
  { label: 'Transfer In', value: 'TRANSFER_IN' },
  { label: 'Transfer Out', value: 'TRANSFER_OUT' }
]

const transactionStatusOptions = [
  { label: 'Pending', value: 'PENDING' },
  { label: 'Confirmed', value: 'CONFIRMED' },
  { label: 'Failed', value: 'FAILED' }
]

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
  if (!formData.value.userId || !formData.value.address) {
    ElMessage.warning('Please fill in required fields')
    return
  }
  dialogLoading.value = true
  try {
    await createWalletAPI(formData.value)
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
  if (transactionForm.value.amount <= 0) {
    ElMessage.warning('Please enter a valid amount')
    return
  }
  dialogLoading.value = true
  try {
    await depositAPI(transactionForm.value.id, transactionForm.value.amount)
    ElMessage.success(t('message.operationSuccess'))
    transactionForm.value = { id: 0, amount: 0 }
    getList()
  } catch (error) {
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleWithdraw = async () => {
  if (transactionForm.value.amount <= 0) {
    ElMessage.warning('Please enter a valid amount')
    return
  }
  dialogLoading.value = true
  try {
    await withdrawAPI(transactionForm.value.id, transactionForm.value.amount)
    ElMessage.success(t('message.operationSuccess'))
    transactionForm.value = { id: 0, amount: 0 }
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
  const option = statusOptions.find(s => s.value === status)
  return option?.label || status
}

const getChainTypeLabel = (type: string) => {
  const option = chainTypeOptions.find(c => c.value === type)
  return option?.label || type
}

const getTransactionTypeLabel = (type: string) => {
  const option = transactionTypeOptions.find(t => t.value === type)
  return option?.label || type
}

const getTransactionStatusLabel = (status: string) => {
  const option = transactionStatusOptions.find(s => s.value === status)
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
  detailDialogVisible.value = false
  createDialogVisible.value = false
  if (type === 'deposit') {
    detailDialogVisible.value = true
  } else {
    detailDialogVisible.value = true
  }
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
    openTransactionDialog
  }
}
