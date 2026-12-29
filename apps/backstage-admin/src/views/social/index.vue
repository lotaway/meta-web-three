<script setup lang="ts">
import { Plus } from '@element-plus/icons-vue'
import { useSocialCommerce } from './useSocialCommerce'

const {
  t,
  activeTab,
  groupBuyLoading,
  groupBuyList,
  shareLoading,
  shareList,
  distributionLoading,
  distributionList,
  communityLoading,
  communityList,
  orderLoading,
  orderList,
  dialogVisible,
  dialogLoading,
  dialogType,
  groupBuyFormData,
  shareFormData,
  communityFormData,
  dialogTitle,
  handleTabChange,
  handleAdd,
  handleSubmit,
  getStatusType,
  getStatusLabel,
  getRewardTypeLabel,
  formatMoney,
  formatRewardAmount,
  formatTime
} = useSocialCommerce()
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
