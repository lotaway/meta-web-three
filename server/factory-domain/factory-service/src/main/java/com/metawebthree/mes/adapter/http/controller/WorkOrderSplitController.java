package com.metawebthree.mes.adapter.http.controller;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.mes.common.MesPermissions;
import com.metawebthree.mes.domain.entity.WorkOrder;
import com.metawebthree.mes.domain.entity.WorkOrderSplitRule;
import com.metawebthree.mes.domain.entity.BomBillOfMaterials;
import com.metawebthree.mes.domain.repository.WorkOrderSplitRuleRepository;
import com.metawebthree.mes.domain.repository.BomRepository;
import com.metawebthree.mes.domain.service.WorkOrderSplitService;
import jakarta.validation.Valid;
import jakarta.validation.constraints.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;
import java.util.List;

@RestController
@RequestMapping("/api/mes/work-order-splits")
public class WorkOrderSplitController {
    private final WorkOrderSplitRuleRepository rules;
    private final WorkOrderSplitService service;
    private final BomRepository bomRepository;
    public WorkOrderSplitController(WorkOrderSplitRuleRepository rules, WorkOrderSplitService service, BomRepository bomRepository) {
        this.rules = rules;
        this.service = service;
        this.bomRepository = bomRepository;
    }

    public record RuleRequest(@NotBlank String ruleCode, @NotBlank String ruleName,
            @NotNull @Pattern(regexp = "BY_QUANTITY|BY_BOM|BY_PROCESS|MANUAL") String splitType,
            @Positive Integer splitQuantity, @Min(2) @Max(1000) Integer maxChildOrders, String bomId) {}
    public record SplitRequest(@NotNull @Positive Long ruleId,
            @Size(min = 2, max = 1000) List<@NotNull @Positive Integer> quantities) {}

    @PostMapping("/rules")
    @RequirePermission(MesPermissions.WORK_ORDER_CREATE)
    public WorkOrderSplitRule createRule(@Valid @RequestBody RuleRequest request) {
        if ("BY_QUANTITY".equals(request.splitType()) && request.splitQuantity() == null)
            throw new IllegalArgumentException("BY_QUANTITY requires splitQuantity");
        validateBomRule(request);
        WorkOrderSplitRule rule = new WorkOrderSplitRule();
        rule.create(request.ruleName(), request.ruleCode(), request.splitType());
        rule.setSplitQuantity(request.splitQuantity());
        rule.setMaxChildOrders(request.maxChildOrders());
        rule.setBomId(request.bomId());
        return rules.save(rule);
    }

    private void validateBomRule(RuleRequest request) {
        if (!"BY_BOM".equals(request.splitType())) {
            if (request.bomId() != null) throw new IllegalArgumentException("BOM ID is only valid for BY_BOM rules");
            return;
        }
        if (request.bomId() == null || !request.bomId().matches("[1-9][0-9]*")) {
            throw new IllegalArgumentException("BY_BOM requires a positive BOM ID");
        }
        long bomId;
        try {
            bomId = Long.parseLong(request.bomId());
        } catch (NumberFormatException error) {
            throw new IllegalArgumentException("BOM ID is outside the supported range", error);
        }
        BomBillOfMaterials bom = bomRepository.findById(bomId)
                .orElseThrow(() -> new IllegalArgumentException("BOM not found: " + request.bomId()));
        if (!"MAIN".equals(bom.getBomType()) || !"ACTIVE".equals(bom.getStatus())
                || !"ACTIVE".equals(bom.getVersionStatus())) {
            throw new IllegalArgumentException("BY_BOM requires an active MAIN BOM");
        }
    }

    @GetMapping("/rules")
    @RequirePermission(MesPermissions.WORK_ORDER_READ)
    public List<WorkOrderSplitRule> listRules() { return rules.findAll(); }

    @GetMapping("/rules/{id}")
    @RequirePermission(MesPermissions.WORK_ORDER_READ)
    public WorkOrderSplitRule rule(@PathVariable Long id) {
        return rules.findById(id).orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND));
    }

    @PostMapping("/{parentId}")
    @RequirePermission(MesPermissions.WORK_ORDER_UPDATE)
    public List<WorkOrder> split(@PathVariable Long parentId, @Valid @RequestBody SplitRequest request) {
        WorkOrder parent = new WorkOrder();
        parent.setId(parentId);
        WorkOrderSplitRule rule = rule(request.ruleId());
        if ("MANUAL".equals(rule.getSplitType())) return service.splitManually(parent, rule, request.quantities());
        if (request.quantities() != null) throw new IllegalArgumentException("Batch split does not accept quantities");
        return service.splitWorkOrder(parent, request.ruleId());
    }

    @GetMapping("/{parentId}/children")
    @RequirePermission(MesPermissions.WORK_ORDER_READ)
    public List<WorkOrder> children(@PathVariable Long parentId) { return service.getChildWorkOrders(parentId); }
}
