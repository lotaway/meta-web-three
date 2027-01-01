import { defineStore } from 'pinia'
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '@/locales'
import type {
  PokayokeRule,
  RuleStatus,
  RuleType,
  CreateRuleRequest,
  UpdateRuleRequest,
} from '@/apis/pokayokeRule'
import {
  getRuleListAPI,
  getRuleByIdAPI,
  createRuleAPI,
  updateRuleAPI,
  deleteRuleAPI,
  activateRuleAPI,
  deactivateRuleAPI,
  getActiveRulesAPI,
  getRulesByWorkstationAPI,
} from '@/apis/pokayokeRule'

class PokayokeRuleStoreClient {
  rules = ref<PokayokeRule[]>([])
  currentRule = ref<PokayokeRule | null>(null)
  loading = ref(false)
  total = ref(0)
  listRequestId = 0
  detailRequestId = 0

  async fetchRules(params?: { status?: RuleStatus; ruleType?: RuleType }) {
    const requestId = ++this.listRequestId
    this.loading.value = true
    try {
      const res = await getRuleListAPI(params)
      if (requestId !== this.listRequestId) return
      const data = res.data
      this.rules.value = data || []
      this.total.value = data?.length || 0
    } catch (error: unknown) {
      if (requestId === this.listRequestId) {
        console.error('Failed to fetch poka-yoke rules:', error)
        ElMessage.error(t('message.operationFailed'))
        this.rules.value = []
        this.total.value = 0
      }
    } finally {
      if (requestId === this.listRequestId) this.loading.value = false
    }
  }

  async fetchRuleById(id: number) {
    const requestId = ++this.detailRequestId
    this.loading.value = true
    try {
      const res = await getRuleByIdAPI(id)
      if (requestId !== this.detailRequestId) return null
      const data = res.data
      this.currentRule.value = data
      return data
    } catch (error: unknown) {
      if (requestId === this.detailRequestId) {
        console.error('Failed to fetch poka-yoke rule detail:', error)
        ElMessage.error(t('message.operationFailed'))
        this.currentRule.value = null
      }
      return null
    } finally {
      if (requestId === this.detailRequestId) this.loading.value = false
    }
  }

  async createRule(rule: CreateRuleRequest) {
    const res = await createRuleAPI(rule)
    const data = res.data
    this.rules.value.push(data)
    return data
  }

  async updateRule(id: number, rule: UpdateRuleRequest) {
    const res = await updateRuleAPI(id, rule)
    const data = res.data
    const index = this.rules.value.findIndex(r => r.id === id)
    if (index !== -1) this.rules.value[index] = data
    if (this.currentRule.value?.id === id) this.currentRule.value = data
    return data
  }

  async deleteRule(id: number) {
    await deleteRuleAPI(id)
    this.rules.value = this.rules.value.filter(r => r.id !== id)
    if (this.currentRule.value?.id === id) this.currentRule.value = null
  }

  async activateRule(id: number) {
    await activateRuleAPI(id)
    const rule = this.rules.value.find(r => r.id === id)
    if (rule) rule.status = 'ACTIVE'
  }

  async deactivateRule(id: number) {
    await deactivateRuleAPI(id)
    const rule = this.rules.value.find(r => r.id === id)
    if (rule) rule.status = 'INACTIVE'
  }

  async fetchActiveRules() {
    return getActiveRulesAPI()
  }

  async fetchRulesByWorkstation(workstationId: string) {
    return getRulesByWorkstationAPI(workstationId)
  }
}

export const usePokayokeRuleStore = defineStore('pokayokeRule', () => {
  const client = new PokayokeRuleStoreClient()
  return {
    rules: client.rules,
    currentRule: client.currentRule,
    loading: client.loading,
    total: client.total,
    fetchRules: (params?: { status?: RuleStatus; ruleType?: RuleType }) => client.fetchRules(params),
    fetchRuleById: (id: number) => client.fetchRuleById(id),
    createRule: (rule: CreateRuleRequest) => client.createRule(rule),
    updateRule: (id: number, rule: UpdateRuleRequest) => client.updateRule(id, rule),
    deleteRule: (id: number) => client.deleteRule(id),
    activateRule: (id: number) => client.activateRule(id),
    deactivateRule: (id: number) => client.deactivateRule(id),
    fetchActiveRules: () => client.fetchActiveRules(),
    fetchRulesByWorkstation: (workstationId: string) => client.fetchRulesByWorkstation(workstationId),
  }
})
