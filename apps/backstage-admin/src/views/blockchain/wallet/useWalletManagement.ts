import { computed, ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import { useI18n } from 'vue-i18n'
import {
  getWalletsAPI,
  getWalletByIdAPI,
  getWalletTransactionsAPI,
  createWalletAPI,
  depositAPI,
  withdrawAPI,
  freezeWalletAPI,
  activateWalletAPI,
  type Wallet,
  type WalletTransaction,
  type WalletQueryParam
} from '@/apis/wallet'

type Translate = ReturnType<typeof useI18n>['t']

function createWalletListState() {
  return {
    listQuery: ref<WalletQueryParam>({ pageNum: 1, pageSize: 10 }),
    list: ref<Wallet[]>([]),
    listLoading: ref(true),
    total: ref(0)
  }
}

function createWalletDialogState() {
  return {
    detailDialogVisible: ref(false),
    createDialogVisible: ref(false),
    balanceActionDialogVisible: ref(false),
    transactionActionType: ref<'deposit' | 'withdraw'>('deposit'),
    dialogLoading: ref(false),
    selectedWallet: ref<Wallet | null>(null)
  }
}

function createWalletTransactionState() {
  return {
    transactions: ref<WalletTransaction[]>([]),
    transactionLoading: ref(false),
    transactionPage: ref(1),
    transactionTotal: ref(0),
    transactionForm: ref({ id: 0, amount: 0 })
  }
}

function createWalletFormState() {
  return { formData: ref({ userId: '', chainType: 'ETHEREUM', address: '' }) }
}

function createWalletOptions(t: Translate) {
  return {
    chainTypeOptions: [
      { label: 'Ethereum', value: 'ETHEREUM' },
      { label: 'Polygon', value: 'POLYGON' },
      { label: 'BSC', value: 'BSC' },
      { label: 'Solana', value: 'SOLANA' },
      { label: 'Polkadot', value: 'POLKADOT' }
    ],
    statusOptions: computed(() => [
      { label: t('walletMessages.statusActive'), value: 'ACTIVE' },
      { label: t('walletMessages.statusFrozen'), value: 'FROZEN' },
      { label: t('walletMessages.statusClosed'), value: 'CLOSED' }
    ])
  }
}

function createWalletState(t: Translate) {
  return { ...createWalletListState(), ...createWalletDialogState(), ...createWalletTransactionState(), ...createWalletFormState(), ...createWalletOptions(t) }
}

type WalletState = ReturnType<typeof createWalletState>

async function loadWalletList(state: WalletState, t: Translate) {
  state.listLoading.value = true
  try {
    const response = await getWalletsAPI(state.listQuery.value)
    state.list.value = response.data.list || []
    state.total.value = response.data.total || 0
  } catch {
    ElMessage.error(t('message.operationFailed'))
    state.list.value = []
  } finally {
    state.listLoading.value = false
  }
}

async function loadWalletTransactions(state: WalletState, t: Translate) {
  if (!state.selectedWallet.value) return
  state.transactionLoading.value = true
  try {
    const response = await getWalletTransactionsAPI(state.selectedWallet.value.id, {
      pageNum: state.transactionPage.value, pageSize: 10
    })
    state.transactions.value = response.data.list || []
    state.transactionTotal.value = response.data.total || 0
  } catch {
    ElMessage.error(t('message.operationFailed'))
    state.transactions.value = []
    state.transactionTotal.value = 0
  } finally {
    state.transactionLoading.value = false
  }
}

function createWalletLoaders(state: WalletState, t: Translate) {
  return {
    getList: () => loadWalletList(state, t),
    getTransactions: () => loadWalletTransactions(state, t)
  }
}

type WalletLoaders = ReturnType<typeof createWalletLoaders>

function createWalletListActions(state: WalletState, loaders: WalletLoaders) {
  const handleSearch = () => loaders.getList()
  const handleReset = () => {
    state.listQuery.value = { pageNum: 1, pageSize: 10 }
    return loaders.getList()
  }
  return { handleSearch, handleReset }
}

async function createWalletAction(state: WalletState, loaders: WalletLoaders, t: Translate) {
  if (!state.formData.value.userId.trim() || !state.formData.value.address.trim()) return ElMessage.warning(t('walletMessages.requiredFields'))
  state.dialogLoading.value = true
  try {
    await createWalletAPI({
      ...state.formData.value, userId: state.formData.value.userId.trim(), address: state.formData.value.address.trim()
    })
    ElMessage.success(t('message.operationSuccess'))
    state.createDialogVisible.value = false
    state.formData.value = { userId: '', chainType: 'ETHEREUM', address: '' }
    await loaders.getList()
  } catch {
    ElMessage.error(t('message.operationFailed'))
  } finally {
    state.dialogLoading.value = false
  }
}

async function viewWalletDetail(state: WalletState, row: Wallet, loaders: WalletLoaders, t: Translate) {
  try {
    const response = await getWalletByIdAPI(row.id)
    state.selectedWallet.value = response.data
    state.transactionPage.value = 1
    state.detailDialogVisible.value = true
    await loaders.getTransactions()
  } catch {
    ElMessage.error(t('message.operationFailed'))
  }
}

async function submitWalletBalanceAction(state: WalletState, loaders: WalletLoaders, t: Translate, action: typeof depositAPI | typeof withdrawAPI) {
  const { id, amount } = state.transactionForm.value
  if (!Number.isFinite(amount) || amount <= 0) return ElMessage.warning(t('walletMessages.invalidAmount'))
  state.dialogLoading.value = true
  try {
    const response = await action(id, amount)
    state.selectedWallet.value = response.data
    ElMessage.success(t('message.operationSuccess'))
    state.transactionForm.value = { id: 0, amount: 0 }
    state.balanceActionDialogVisible.value = false
    await Promise.all([loaders.getList(), loaders.getTransactions()])
  } catch {
    ElMessage.error(t('message.operationFailed'))
  } finally {
    state.dialogLoading.value = false
  }
}

async function updateWalletStatus(state: WalletState, row: Wallet, loaders: WalletLoaders, t: Translate, action: typeof freezeWalletAPI | typeof activateWalletAPI) {
  try {
    await action(row.id)
    ElMessage.success(t('message.operationSuccess'))
    await loaders.getList()
  } catch {
    ElMessage.error(t('message.operationFailed'))
  }
}

function createWalletMutationActions(state: WalletState, loaders: WalletLoaders, t: Translate) {
  return {
    handleCreate: () => createWalletAction(state, loaders, t),
    handleViewDetail: (row: Wallet) => viewWalletDetail(state, row, loaders, t),
    handleDeposit: () => submitWalletBalanceAction(state, loaders, t, depositAPI),
    handleWithdraw: () => submitWalletBalanceAction(state, loaders, t, withdrawAPI),
    handleFreeze: (row: Wallet) => updateWalletStatus(state, row, loaders, t, freezeWalletAPI),
    handleActivate: (row: Wallet) => updateWalletStatus(state, row, loaders, t, activateWalletAPI)
  }
}

function createWalletDisplayActions(state: WalletState) {
  const getStatusLabel = (status: string) => state.statusOptions.value.find(option => option.value === status)?.label || status
  const getChainTypeLabel = (type: string) => state.chainTypeOptions.find(option => option.value === type)?.label || type
  const getStatusType = (status: string): 'info' | 'warning' | 'primary' | 'success' | 'danger' => {
    const statusMap: Record<string, 'info' | 'warning' | 'primary' | 'success' | 'danger'> = {
      ACTIVE: 'success', FROZEN: 'warning', CLOSED: 'danger', PENDING: 'warning', CONFIRMED: 'success', FAILED: 'danger'
    }
    return statusMap[status] || 'info'
  }
  const getChainTypeColor = (type: string) => {
    const colorMap: Record<string, string> = {
      ETHEREUM: '#627eea', POLYGON: '#8247e5', BSC: '#f3ba2f', SOLANA: '#9945ff', POLKADOT: '#e6007a'
    }
    return colorMap[type] || '#666'
  }
  return { getStatusLabel, getChainTypeLabel, getStatusType, getChainTypeColor }
}

function createWalletDialogActions(state: WalletState, mutations: ReturnType<typeof createWalletMutationActions>) {
  const openTransactionDialog = (row: Wallet, type: 'deposit' | 'withdraw') => {
    state.selectedWallet.value = row
    state.transactionForm.value = { id: row.id, amount: 0 }
    state.transactionActionType.value = type
    state.detailDialogVisible.value = false
    state.balanceActionDialogVisible.value = true
  }
  const handleTransactionAction = () => state.transactionActionType.value === 'deposit' ? mutations.handleDeposit() : mutations.handleWithdraw()
  return { openTransactionDialog, handleTransactionAction }
}

export const useWalletManagement = () => {
  const { t } = useI18n()
  const state = createWalletState(t)
  const loaders = createWalletLoaders(state, t)
  const listActions = createWalletListActions(state, loaders)
  const mutationActions = createWalletMutationActions(state, loaders, t)
  const displayActions = createWalletDisplayActions(state)
  const dialogActions = createWalletDialogActions(state, mutationActions)
  onMounted(() => { void loaders.getList() })
  return { t, ...state, ...loaders, ...listActions, ...mutationActions, ...displayActions, ...dialogActions }
}
