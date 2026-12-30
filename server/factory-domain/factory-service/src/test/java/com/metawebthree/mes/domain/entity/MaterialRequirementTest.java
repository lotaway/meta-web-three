package com.metawebthree.mes.domain.entity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class MaterialRequirementTest {

    @Test
    void issueScrapAndReturn_shouldPreserveDecimalQuantitiesAndScrapFloor() {
        MaterialRequirement requirement = requirement();
        MaterialRequirement.MaterialRequirementItem item = item("1.234567890123");
        requirement.addItem(item);
        requirement.confirm();

        requirement.issueItem(11L, new BigDecimal("0.500000000000"));
        requirement.recordScrap(11L, new BigDecimal("0.200000000000"));

        assertThrows(IllegalArgumentException.class,
                () -> requirement.cancelIssueItem(11L, new BigDecimal("0.400000000000")));

        requirement.cancelIssueItem(11L, new BigDecimal("0.300000000000"));

        assertEquals(new BigDecimal("0.200000000000"), item.getIssuedQuantity());
        assertEquals(new BigDecimal("1.034567890123"), item.getPendingQuantity());
        assertEquals(new BigDecimal("0.200000000000"), item.getScrapQuantity());
        assertEquals(MaterialRequirement.RequirementStatus.PARTIALLY_ISSUED.name(), requirement.getStatus());
        assertThrows(IllegalArgumentException.class,
                () -> requirement.cancelIssueItem(11L, new BigDecimal("0.200000000000")));
    }

    @Test
    void issueAndScrap_shouldRejectQuantitiesOutsideIssuedAndPendingBalances() {
        MaterialRequirement requirement = requirement();
        MaterialRequirement.MaterialRequirementItem item = item("2.500000000000");
        requirement.addItem(item);
        requirement.confirm();

        assertThrows(IllegalArgumentException.class,
                () -> requirement.issueItem(11L, new BigDecimal("2.500000000001")));

        requirement.issueItem(11L, new BigDecimal("1.000000000000"));

        assertThrows(IllegalArgumentException.class,
                () -> requirement.recordScrap(11L, new BigDecimal("1.000000000001")));
        assertThrows(IllegalArgumentException.class,
                () -> requirement.cancelIssueItem(11L, new BigDecimal("1.000000000001")));
    }

    private MaterialRequirement requirement() {
        MaterialRequirement requirement = new MaterialRequirement();
        requirement.create("MR-1", "WO-1", "P-1", "Product", 10);
        return requirement;
    }

    private MaterialRequirement.MaterialRequirementItem item(String quantity) {
        MaterialRequirement.MaterialRequirementItem item = new MaterialRequirement.MaterialRequirementItem();
        item.create(1L, "M-1", "Material", new BigDecimal(quantity), "EA", "Each");
        item.setId(11L);
        return item;
    }
}
