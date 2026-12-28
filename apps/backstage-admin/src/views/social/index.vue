<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Plus } from '@element-plus/icons-vue'
import {
  getGroupBuyActivityListAPI,
  getShareRewardConfigListAPI,
  getDistributionRelationListAPI,
  getCommunityListAPI,
  getGroupBuyOrderListAPI,
  createGroupBuyActivityAPI,
  createShareRewardConfigAPI,
  createCommunityAPI,
  type GroupBuyActivity,
  type ShareRewardConfig,
  type DistributionRelation,
  type Community,
  type GroupBuyOrder
} from '@/apis/social'

const { t } = useI18n()
type ListKey = 'groupBuy' | 'share' | 'distribution' | 'community' | 'order'
type DialogType = 'groupBuy' | 'share' | 'community'

const activeTab = ref<ListKey>('groupBuy')
const groupBuyLoading = ref(false)
const groupBuyList = ref<GroupBuyActivity[]>([])
const shareLoading = ref(false)
const shareList = ref<ShareRewardConfig[]>([])
const distributionLoading = ref(false)
const distributionList = ref<DistributionRelation[]>([])
const communityLoading = ref(false)
const communityList = ref<Community[]>([])
const orderLoading = ref(false)
const orderList = ref<GroupBuyOrder[]>([])
const dialogVisible = ref(false)
const dialogLoading = ref(false)
const dialogType = ref<DialogType>('groupBuy')
const groupBuyFormData = ref({
  activityName: '',
  productId: 0,
  groupPrice: 0,
  originalPrice: 0,
  requiredCount: 2,
  startTime: '',
  endTime: ''
})
const shareFormData = ref({
  name: '',
  rewardType: 1,
  fixedAmount: 0,
  percentage: 0,
  maxRewardCount: 0,
  maxRewardAmount: 0,
  validFrom: '',
  validTo: ''
})
const communityFormData = ref({
  name: '',
  description: '',
  ownerId: 0,
  avatarUrl: '',
  maxMembers: 100
})
const dialogTitle = computed(() => {
  const labels = {
    groupBuy: t('socialCommerce.groupBuy'),
    share: t('socialCommerce.shareRewards'),
    community: t('socialCommerce.community')
  }
  return t('socialCommerce.addTitle', { type: labels[dialogType.value] })
})

const requestIds: Record<ListKey, number> = {
  groupBuy: 0,
  share: 0,
  distribution: 0,
  community: 0,
  order: 0
}
let disposed = false

onBeforeUnmount(() => {
  disposed = true
  Object.keys(requestIds).forEach(key => {
    requestIds[key as ListKey] += 1
  })
})

const runListRequest = async <T>(
  key: ListKey,
  request: () => Promise<{ data: { data?: T[]; total?: number } }>,
  update: (items: T[]) => void,
  setLoading: (value: boolean) => void,
  label: string
) => {
  const requestId = ++requestIds[key]
  setLoading(true)
  try {
    const response = await request()
    if (disposed || requestId !== requestIds[key]) return
    update(response.data?.data ?? [])
  } catch (error: unknown) {
    if (disposed || requestId !== requestIds[key]) return
    console.error(`Failed to load social commerce ${key}:`, error)
    ElMessage.error(t('socialCommerce.loadFailed', { resource: label }))
  } finally {
    if (!disposed && requestId === requestIds[key]) setLoading(false)
  }
}

const getGroupBuyList = () => runListRequest(
  'groupBuy',
  () => getGroupBuyActivityListAPI({ pageNum: 1, pageSize: 10 }),
  items => { groupBuyList.value = items },
  value => { groupBuyLoading.value = value },
  t('socialCommerce.groupBuy')
)

const getShareList = () => runListRequest(
  'share',
  () => getShareRewardConfigListAPI({ pageNum: 1, pageSize: 10 }),
  items => { shareList.value = items },
  value => { shareLoading.value = value },
  t('socialCommerce.shareRewards')
)

const getDistributionList = () => runListRequest(
  'distribution',
  () => getDistributionRelationListAPI({ pageNum: 1, pageSize: 10 }),
  items => { distributionList.value = items },
  value => { distributionLoading.value = value },
  t('socialCommerce.distribution')
)

const getCommunityList = () => runListRequest(
  'community',
  () => getCommunityListAPI({ pageNum: 1, pageSize: 10 }),
  items => { communityList.value = items },
  value => { communityLoading.value = value },
  t('socialCommerce.community')
)

const getOrderList = () => runListRequest(
  'order',
  () => getGroupBuyOrderListAPI({ pageNum: 1, pageSize: 10 }),
  items => { orderList.value = items },
  value => { orderLoading.value = value },
  t('socialCommerce.orders')
)

const tabLoaders: Record<ListKey, () => Promise<void>> = {
  groupBuy: getGroupBuyList,
  share: getShareList,
  distribution: getDistributionList,
  community: getCommunityList,
  order: getOrderList
}

const handleTabChange = (tab: string) => {
  if (!(tab in tabLoaders)) return
  activeTab.value = tab as ListKey
  void tabLoaders[activeTab.value]()
}

const resetForms = () => {
  groupBuyFormData.value = {
    activityName: '',
    productId: 0,
    groupPrice: 0,
    originalPrice: 0,
    requiredCount: 2,
    startTime: '',
    endTime: ''
  }
  shareFormData.value = {
    name: '',
    rewardType: 1,
    fixedAmount: 0,
    percentage: 0,
    maxRewardCount: 0,
    maxRewardAmount: 0,
    validFrom: '',
    validTo: ''
  }
  communityFormData.value = {
    name: '',
    description: '',
    ownerId: 0,
    avatarUrl: '',
    maxMembers: 100
  }
}

const handleAdd = (type: DialogType) => {
  resetForms()
  dialogType.value = type
  dialogVisible.value = true
}

const validateForm = () => {
  if (dialogType.value === 'groupBuy') {
    const form = groupBuyFormData.value
    const validDates = !form.startTime || !form.endTime || new Date(form.startTime).getTime() < new Date(form.endTime).getTime()
    return Boolean(form.activityName.trim()) && Number.isSafeInteger(form.productId) && form.productId > 0 &&
      Number.isSafeInteger(form.groupPrice) && form.groupPrice > 0 && Number.isSafeInteger(form.originalPrice) && form.originalPrice >= form.groupPrice &&
      Number.isSafeInteger(form.requiredCount) && form.requiredCount >= 2 && validDates
  }
  if (dialogType.value === 'share') {
    const form = shareFormData.value
    const validReward = form.rewardType === 1 ? Number.isFinite(form.fixedAmount) && form.fixedAmount > 0 : Number.isFinite(form.percentage) && form.percentage > 0 && form.percentage <= 1
    const validDates = !form.validFrom || !form.validTo || new Date(form.validFrom).getTime() < new Date(form.validTo).getTime()
    return Boolean(form.name.trim()) && validReward && Number.isSafeInteger(form.maxRewardCount) && form.maxRewardCount >= 0 && Number.isFinite(form.maxRewardAmount) && form.maxRewardAmount >= 0 && validDates
  }
  return Boolean(communityFormData.value.name.trim()) &&
    Number.isSafeInteger(communityFormData.value.ownerId) && communityFormData.value.ownerId > 0 &&
    Number.isSafeInteger(communityFormData.value.maxMembers) && communityFormData.value.maxMembers > 0
}

const createHandlers: Record<DialogType, () => Promise<void>> = {
  groupBuy: async () => {
    await createGroupBuyActivityAPI({
      ...groupBuyFormData.value,
      activityName: groupBuyFormData.value.activityName.trim(),
      startTime: groupBuyFormData.value.startTime || undefined,
      endTime: groupBuyFormData.value.endTime || undefined
    })
  },
  share: async () => {
    await createShareRewardConfigAPI({
      ...shareFormData.value,
      name: shareFormData.value.name.trim(),
      validFrom: shareFormData.value.validFrom || undefined,
      validTo: shareFormData.value.validTo || undefined
    })
  },
  community: async () => {
    await createCommunityAPI({
      ...communityFormData.value,
      name: communityFormData.value.name.trim(),
      description: communityFormData.value.description.trim() || undefined,
      avatarUrl: communityFormData.value.avatarUrl.trim() || undefined
    })
  }
}

const handleSubmit = async () => {
  if (dialogLoading.value) return
  if (!validateForm()) {
    ElMessage.warning(t('socialCommerce.invalidForm'))
    return
  }
  dialogLoading.value = true
  try {
    await createHandlers[dialogType.value]()
    if (disposed) return
    dialogVisible.value = false
    ElMessage.success(t('socialCommerce.createSuccess'))
    await tabLoaders[activeTab.value]()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create social commerce record:', error)
    ElMessage.error(t('socialCommerce.createFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const getStatusType = (status: string): 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info',
    ACTIVE: 'success',
    ENDED: 'warning',
    CANCELLED: 'danger',
    SUCCESS: 'success',
    FAILED: 'danger',
    REFUNDED: 'warning'
  }
  return map[status]
}

const getStatusLabel = (status: string) =>
  t(`socialCommerce.status.${status.toLowerCase()}`)

const getRewardTypeLabel = (type: number) =>
  type === 1 ? t('socialCommerce.fixedAmountType') : t('socialCommerce.percentageType')

const formatMoney = (amount: number | undefined) =>
  `${((amount ?? 0) / 100).toFixed(2)}`

const formatRewardAmount = (amount: number | undefined) =>
  `${(amount ?? 0).toFixed(2)}`

const formatTime = (time: string | undefined) => {
  if (!time) return '-'
  const date = new Date(time)
  return Number.isNaN(date.getTime()) ? '-' : date.toLocaleString()
}

onMounted(getGroupBuyList)
</script>


<template>
  <div class="social-commerce-container">
    <el-tabs v-model="activeTab" @tab-change="handleTabChange">
      <el-tab-pane  :label="t('socialCommerce.groupBuy')" name="groupBuy">
        <el-card>
          <div class="toolbar">
            <el-button type="primary" :icon="Plus" @click="handleAdd('groupBuy')">{{ t('socialCommerce.addActivity') }}</el-button>
          </div>
          <el-table v-loading="groupBuyLoading" :data="groupBuyList" border stripe>
            <el-table-column prop="id"  :label="t('socialCommerce.id')" width="80" />
            <el-table-column prop="activityName"  :label="t('socialCommerce.activityName')" min-width="150" />
            <el-table-column prop="productId"  :label="t('socialCommerce.productId')" width="100" />
            <el-table-column prop="groupPrice"  :label="t('socialCommerce.groupPrice')" width="100">
              <template #default="{ row }">
                ${{ formatMoney(row.groupPrice) }}
              </template>
            </el-table-column>
            <el-table-column prop="requiredCount"  :label="t('socialCommerce.requiredCount')" width="80" />
            <el-table-column prop="currentCount"  :label="t('socialCommerce.currentCount')" width="80" />
            <el-table-column prop="status"  :label="t('socialCommerce.statusLabel')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status || '')">{{ getStatusLabel(row.status) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="endTime"  :label="t('socialCommerce.endTime')" width="160">
              <template #default="{ row }">
                {{ formatTime(row.endTime) }}
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>

      <el-tab-pane  :label="t('socialCommerce.shareRewards')" name="share">
        <el-card>
          <div class="toolbar">
            <el-button type="primary" :icon="Plus" @click="handleAdd('share')">{{ t('socialCommerce.addConfig') }}</el-button>
          </div>
          <el-table v-loading="shareLoading" :data="shareList" border stripe>
            <el-table-column prop="id"  :label="t('socialCommerce.id')" width="80" />
            <el-table-column prop="configName"  :label="t('socialCommerce.configName')" min-width="150" />
            <el-table-column prop="rewardType" :label="t('socialCommerce.rewardType')" width="120">
              <template #default="{ row }">{{ getRewardTypeLabel(row.rewardType) }}</template>
            </el-table-column>
            <el-table-column prop="fixedAmount"  :label="t('socialCommerce.fixedAmount')" width="120">
              <template #default="{ row }">
                ${{ formatRewardAmount(row.fixedAmount) }}
              </template>
            </el-table-column>
            <el-table-column prop="percentage"  :label="t('socialCommerce.percentage')" width="100">
              <template #default="{ row }">
                {{ (row.percentage || 0) * 100 }}%
              </template>
            </el-table-column>
            <el-table-column prop="status"  :label="t('socialCommerce.statusLabel')" width="80">
              <template #default="{ row }">
                <el-tag :type="row.status === 1 ? 'success' : 'info'">{{ row.status === 1 ? t('socialCommerce.active') : t('socialCommerce.inactive') }}</el-tag>
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>

      <el-tab-pane  :label="t('socialCommerce.distribution')" name="distribution">
        <el-card>
          <el-table v-loading="distributionLoading" :data="distributionList" border stripe>
            <el-table-column prop="id"  :label="t('socialCommerce.id')" width="80" />
            <el-table-column prop="userId"  :label="t('socialCommerce.userId')" width="100" />
            <el-table-column prop="referrerId"  :label="t('socialCommerce.referrerId')" width="100" />
            <el-table-column prop="level"  :label="t('socialCommerce.level')" width="80" />
            <el-table-column prop="rootReferrerId"  :label="t('socialCommerce.rootReferrer')" width="120" />
            <el-table-column prop="status"  :label="t('socialCommerce.statusLabel')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status || '')">{{ getStatusLabel(row.status) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="bindTime"  :label="t('socialCommerce.bindTime')" width="160">
              <template #default="{ row }">
                {{ formatTime(row.bindTime) }}
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>

      <el-tab-pane  :label="t('socialCommerce.community')" name="community">
        <el-card>
          <div class="toolbar">
            <el-button type="primary" :icon="Plus" @click="handleAdd('community')">{{ t('socialCommerce.createCommunity') }}</el-button>
          </div>
          <el-table v-loading="communityLoading" :data="communityList" border stripe>
            <el-table-column prop="id"  :label="t('socialCommerce.id')" width="80" />
            <el-table-column prop="communityName"  :label="t('socialCommerce.name')" min-width="150" />
            <el-table-column prop="ownerId"  :label="t('socialCommerce.ownerId')" width="100" />
            <el-table-column prop="memberCount"  :label="t('socialCommerce.members')" width="80" />
            <el-table-column prop="maxMembers"  :label="t('socialCommerce.maxMembers')" width="80" />
            <el-table-column prop="inviteCode"  :label="t('socialCommerce.inviteCode')" width="120" />
            <el-table-column prop="status"  :label="t('socialCommerce.statusLabel')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status || '')">{{ getStatusLabel(row.status) }}</el-tag>
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>

      <el-tab-pane  :label="t('socialCommerce.orders')" name="order">
        <el-card>
          <el-table v-loading="orderLoading" :data="orderList" border stripe>
            <el-table-column prop="id"  :label="t('socialCommerce.orderId')" width="100" />
            <el-table-column prop="activityName"  :label="t('socialCommerce.activity')" min-width="120" />
            <el-table-column prop="userId"  :label="t('socialCommerce.userId')" width="100" />
            <el-table-column prop="productName"  :label="t('socialCommerce.product')" min-width="120" />
            <el-table-column prop="quantity"  :label="t('socialCommerce.quantity')" width="60" />
            <el-table-column prop="totalAmount"  :label="t('socialCommerce.amount')" width="100">
              <template #default="{ row }">
                ${{ formatMoney(row.totalAmount) }}
              </template>
            </el-table-column>
            <el-table-column prop="status"  :label="t('socialCommerce.statusLabel')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status || '')">{{ getStatusLabel(row.status) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="createdAt"  :label="t('socialCommerce.createdAt')" width="160">
              <template #default="{ row }">
                {{ formatTime(row.createdAt) }}
              </template>
            </el-table-column>
          </el-table>
        </el-card>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="min(500px, calc(100vw - 32px))" :close-on-click-modal="false">
      <el-form v-loading="dialogLoading" label-width="120px">
        <template v-if="dialogType === 'groupBuy'">
          <el-form-item  :label="t('socialCommerce.activityName')">
            <el-input v-model="groupBuyFormData.activityName" />
          </el-form-item>
          <el-form-item  :label="t('socialCommerce.productId')">
            <el-input-number v-model="groupBuyFormData.productId" :min="1" :precision="0" style="width: 100%" />
          </el-form-item>
          <el-row :gutter="20">
            <el-col :xs="24" :md="12">
              <el-form-item  :label="t('socialCommerce.groupPrice')">
                <el-input-number v-model="groupBuyFormData.groupPrice" :min="0" :precision="0" style="width: 100%" />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :md="12">
              <el-form-item  :label="t('socialCommerce.originalPrice')">
                <el-input-number v-model="groupBuyFormData.originalPrice" :min="0" :precision="0" style="width: 100%" />
              </el-form-item>
            </el-col>
          </el-row>
          <el-form-item :label="t('socialCommerce.requiredCount')">
            <el-input-number v-model="groupBuyFormData.requiredCount" :min="2" :precision="0" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.startTime')">
            <el-date-picker v-model="groupBuyFormData.startTime" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.endTime')">
            <el-date-picker v-model="groupBuyFormData.endTime" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" style="width: 100%" />
          </el-form-item>
        </template>

        <template v-if="dialogType === 'share'">
          <el-form-item  :label="t('socialCommerce.configName')">
            <el-input v-model="shareFormData.name" />
          </el-form-item>
          <el-form-item  :label="t('socialCommerce.rewardType')">
            <el-select v-model="shareFormData.rewardType" style="width: 100%">
              <el-option  :label="t('socialCommerce.fixedAmount')" :value="1" />
              <el-option  :label="t('socialCommerce.percentage')" :value="2" />
            </el-select>
          </el-form-item>
          <el-row :gutter="20">
            <el-col :xs="24" :md="12">
              <el-form-item  :label="t('socialCommerce.fixedAmount')">
                <el-input-number v-model="shareFormData.fixedAmount" :min="0" :precision="2" :step="0.01" style="width: 100%" />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :md="12">
              <el-form-item  :label="t('socialCommerce.percentage')">
                <el-input-number v-model="shareFormData.percentage" :min="0" :max="1" :step="0.01" style="width: 100%" />
              </el-form-item>
            </el-col>
          </el-row>
          <el-form-item :label="t('socialCommerce.maxRewardCount')">
            <el-input-number v-model="shareFormData.maxRewardCount" :min="0" :precision="0" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.maxRewardAmount')">
            <el-input-number v-model="shareFormData.maxRewardAmount" :min="0" :precision="2" :step="0.01" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.validFrom')">
            <el-date-picker v-model="shareFormData.validFrom" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.validTo')">
            <el-date-picker v-model="shareFormData.validTo" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" style="width: 100%" />
          </el-form-item>
        </template>

        <template v-if="dialogType === 'community'">
          <el-form-item  :label="t('socialCommerce.communityName')">
            <el-input v-model="communityFormData.name" />
          </el-form-item>
          <el-form-item  :label="t('socialCommerce.description')">
            <el-input v-model="communityFormData.description" type="textarea" :rows="2" />
          </el-form-item>
          <el-form-item  :label="t('socialCommerce.ownerId')">
            <el-input-number v-model="communityFormData.ownerId" :min="1" :precision="0" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.maxMembers')">
            <el-input-number v-model="communityFormData.maxMembers" :min="1" :precision="0" style="width: 100%" />
          </el-form-item>
          <el-form-item :label="t('socialCommerce.avatarUrl')">
            <el-input v-model="communityFormData.avatarUrl" />
          </el-form-item>
        </template>
      </el-form>
      <template #footer>
        <el-button :disabled="dialogLoading" @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.social-commerce-container {
  padding: 20px;
}

.toolbar {
  margin-bottom: 15px;
}
</style>